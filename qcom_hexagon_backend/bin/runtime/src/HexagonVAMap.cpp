//===- HexagonVAMap.cpp - PA-to-VA window mapping runtime (DSP) -----------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// Runtime support for `hexagonmem.map_pa_to_va`.
//
// Slot-keyed VA window mapping. One VA window per operand slot (0..N-1),
// reused across all tile iterations for that operand, so DSP VA usage is
// bounded at N_operands × tile_bytes regardless of tile count.
//
// Two mapping backends — chosen at the first call per slot based on whether
// HAP_RESERVE_VA succeeds:
//
//   1. HAP_RESERVE_VA + HAP_MEM_MAP  (preferred, validated in compute_verify.c)
//      Works when the fd is backed by HAP-registered near-DDR memory
//      (e.g. allocated via HAP_apps_mem_request on the DSP side).
//
//   2. HAP_mmap2  (fallback)
//      Works with any fd the OS can mmap, including rpcmem (AP-side) fds that
//      allocate in the extended VA region. Returns a fresh VA each call so the
//      old mapping is unmapped before mapping the new one.
//
// Switching between backends happens transparently per slot.
//
//===----------------------------------------------------------------------===//

#if defined(__hexagon__)
#ifndef FARF_ALWAYS
#define FARF_ALWAYS 1
#endif
#endif
#include "HAP_farf.h"
#include "HAP_mem.h"
#include "PrintRuntimeCommon.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Emit one formatted line through the same channel as PrintRuntimeDSP.cc so
// these diagnostics reach logcat like the [memref-print] records do.
static void hexagon_print_emit_dsp(const char *line) {
#if defined(__hexagon__)
  FARF(ALWAYS, "%s", line);
#else
  printf("%s\n", line);
#endif
}

// Walk the Hexagon frame-pointer chain and print each return address, so a
// fatal path logs a stack trace before the trap. The toolchain's EHABI
// unwinder does not provide _Unwind_Backtrace, so we walk frames manually.
//
// Hexagon ABI: allocframe stores {prev_FP, LR} as a 64-bit pair at the frame
// pointer (r30). At address FP: [FP+0] = caller's FP (low word),
// [FP+4] = return address (high word). The chain ends when FP is 0/unaligned.
// Symbolize the printed PCs offline with:
//   hexagon-addr2line -e lib_mlir_ciface_main.so <pc - so_load_addr>
static void hexagon_print_backtrace_dsp(const char *tag) {
  char buf[128];
  int w = snprintf(buf, sizeof(buf), "[backtrace] %s begin", tag);
  hexagon_print_emit_checked(buf, sizeof(buf), w, hexagon_print_emit_dsp);
#if defined(__hexagon__)
  uintptr_t fp = (uintptr_t)__builtin_frame_address(0);
  for (int depth = 0; depth < 64 && fp && (fp & 0x3) == 0; depth++) {
    uintptr_t next_fp = ((uintptr_t *)fp)[0];
    uintptr_t ret_pc = ((uintptr_t *)fp)[1];
    if (!ret_pc)
      break;
    w = snprintf(buf, sizeof(buf), "[backtrace] #%d pc=0x%lx fp=0x%lx", depth,
                 (unsigned long)ret_pc, (unsigned long)fp);
    hexagon_print_emit_checked(buf, sizeof(buf), w, hexagon_print_emit_dsp);
    if (next_fp <=
        fp) // frames grow toward higher addresses; stop if not monotonic
      break;
    fp = next_fp;
  }
#endif
  w = snprintf(buf, sizeof(buf), "[backtrace] %s end", tag);
  hexagon_print_emit_checked(buf, sizeof(buf), w, hexagon_print_emit_dsp);
}

extern "C" {

#define MAX_OPERAND_SLOTS 16

typedef enum { SLOT_UNINIT, SLOT_HAPMAP, SLOT_MMAP2 } SlotBackend;

static struct {
  SlotBackend backend;
  uint64_t reserved_va; // for HAPMAP: reserved window VA
  size_t reserved_len;
  int mapped;        // 1 if currently mapped in window
  int mapped_fd;     // fd currently mapped into this slot (-1 = none)
  size_t mapped_len; // length passed to HAP_MEM_MAP
  void *mmap2_va;    // for MMAP2: last mapped VA (to unmap next call)
  size_t mmap2_len;
} g_slots[MAX_OPERAND_SLOTS];

static int g_init = 0;

static void init_slots() {
  if (g_init)
    return;
  g_init = 1;
  for (int i = 0; i < MAX_OPERAND_SLOTS; i++) {
    g_slots[i].backend = SLOT_UNINIT;
    g_slots[i].reserved_va = 0;
    g_slots[i].reserved_len = 0;
    g_slots[i].mapped = 0;
    g_slots[i].mapped_fd = -1;
    g_slots[i].mapped_len = 0;
    g_slots[i].mmap2_va = nullptr;
    g_slots[i].mmap2_len = 0;
  }
}

// Print how many slots are currently busy (backend assigned) and the total
// DSP virtual address space held across all slots. For a HAPMAP slot the live
// window is its reserved_len; for an MMAP2 slot it is the currently-mapped
// region (mmap2_len). Emitted through the same channel as [memref-print].
static void print_slot_stats(const char *tag) {
  int busy = 0;
  uint64_t total_va = 0;
  for (int i = 0; i < MAX_OPERAND_SLOTS; i++) {
    if (g_slots[i].backend == SLOT_UNINIT)
      continue;
    busy++;
    if (g_slots[i].backend == SLOT_HAPMAP)
      total_va += (uint64_t)g_slots[i].reserved_len;
    else if (g_slots[i].backend == SLOT_MMAP2)
      total_va += (uint64_t)g_slots[i].mmap2_len;
  }
  char buf[256];
  int w = snprintf(buf, sizeof(buf),
                   "[mapPAToVA] %s busy_slots=%d/%d total_va_bytes=%llu", tag,
                   busy, MAX_OPERAND_SLOTS, (unsigned long long)total_va);
  hexagon_print_emit_checked(buf, sizeof(buf), w, hexagon_print_emit_dsp);
}

static void unmap_hapmap(int slot) {
  if (!g_slots[slot].mapped)
    return;

  HAP_mem_req_payload_t u;
  memset(&u, 0, sizeof(u));
  u.request_id = HAP_MEM_UNMAP;
  u.munmap.dsp_va = g_slots[slot].reserved_va;
  u.munmap.len = g_slots[slot].mapped_len;
  HAP_mem_request(&u);
  g_slots[slot].mapped = 0;
  g_slots[slot].mapped_fd = -1;
  g_slots[slot].mapped_len = 0;
}

static void unreserve_hapmap(int slot) {
  if (!g_slots[slot].reserved_va)
    return;

  HAP_mem_req_payload_t rv;
  memset(&rv, 0, sizeof(rv));
  rv.request_id = HAP_UNRESERVE_VA;
  rv.unreserve.dsp_va = g_slots[slot].reserved_va;
  rv.unreserve.len = g_slots[slot].reserved_len;
  HAP_mem_request(&rv);
  g_slots[slot].reserved_va = 0;
  g_slots[slot].reserved_len = 0;
}

static void *map_hapmap(int slot, int fd, size_t nbytes) {
  // The reservation is reusable capacity, while each mapping can have a
  // different length. Unmap the exact length used by the previous map.
  unmap_hapmap(slot);
  if (nbytes > g_slots[slot].reserved_len)
    return nullptr;

  // Map new tile into the reserved window.
  HAP_mem_req_payload_t m;
  memset(&m, 0, sizeof(m));
  m.request_id = HAP_MEM_MAP;
  m.mmap.fd = fd;
  m.mmap.addr = g_slots[slot].reserved_va;
  m.mmap.len = nbytes;
  m.mmap.prot = HAP_PROT_READ | HAP_PROT_WRITE | HAP_MEM_CACHE_WRITEBACK;
  m.mmap.flags = 0;
  if (HAP_mem_request(&m) != 0) {
    char buf[256];
    int w = snprintf(
        buf, sizeof(buf),
        "[mapPAToVA] HAP_MEM_MAP returned error slot=%d fd=%d nbytes=%zu", slot,
        (int)fd, (size_t)nbytes);
    hexagon_print_emit_checked(buf, sizeof(buf), w, hexagon_print_emit_dsp);
    return nullptr;
  }
  g_slots[slot].mapped = 1;
  g_slots[slot].mapped_fd = fd;
  g_slots[slot].mapped_len = nbytes;
  return (void *)(uintptr_t)g_slots[slot].reserved_va;
}

static void *map_mmap2(int slot, int fd, size_t nbytes) {
  // Unmap previous mapping for this slot.
  if (g_slots[slot].mmap2_va) {
    HAP_munmap2(g_slots[slot].mmap2_va, g_slots[slot].mmap2_len);
    g_slots[slot].mmap2_va = nullptr;
    g_slots[slot].mmap2_len = 0;
    g_slots[slot].mapped_fd = -1;
  }
  void *va = HAP_mmap2(nullptr, nbytes, HAP_PROT_READ | HAP_PROT_WRITE,
                       /*flags=*/0, fd, (long)0);
  if (va == (void *)-1 || va == nullptr) {
    char buf[256];
    int w = snprintf(
        buf, sizeof(buf),
        "[mapPAToVA] HAP_mmap2 returned error slot=%d fd=%d nbytes=%zu", slot,
        (int)fd, (size_t)nbytes);
    hexagon_print_emit_checked(buf, sizeof(buf), w, hexagon_print_emit_dsp);
    return nullptr;
  }
  g_slots[slot].mmap2_va = va;
  g_slots[slot].mmap2_len = nbytes;
  g_slots[slot].mapped_fd = fd;
  return va;
}

static void release_slot(int slot) {
  if (g_slots[slot].backend == SLOT_HAPMAP) {
    unmap_hapmap(slot);
    unreserve_hapmap(slot);
  } else if (g_slots[slot].backend == SLOT_MMAP2) {
    if (g_slots[slot].mmap2_va)
      HAP_munmap2(g_slots[slot].mmap2_va, g_slots[slot].mmap2_len);
    g_slots[slot].mmap2_va = nullptr;
    g_slots[slot].mmap2_len = 0;
  }
  g_slots[slot].backend = SLOT_UNINIT;
  g_slots[slot].mapped = 0;
  g_slots[slot].mapped_fd = -1;
  g_slots[slot].mapped_len = 0;
}

/// Map the per-tile fd into the operand slot's VA window and return the VA.
/// slotIndex: operand index (0..N-1) — reuses same window across tile iters.
/// fd:        per-tile fd (HAP_apps_mem_request or rpcmem).
/// nbytes:    tile size in bytes.
void *mapPAToVA_dsp(int32_t slotIndex, int32_t fd, int64_t nbytes) {
  init_slots();

  {
    char buf[256];
    int w =
        snprintf(buf, sizeof(buf), "[mapPAToVA] call slot=%d fd=%d nbytes=%lld",
                 (int)slotIndex, (int)fd, (long long)nbytes);
    hexagon_print_emit_checked(buf, sizeof(buf), w, hexagon_print_emit_dsp);
    print_slot_stats("on-entry");
  }

  if (slotIndex < 0 || slotIndex >= MAX_OPERAND_SLOTS) {
    char buf[256];
    int w = snprintf(buf, sizeof(buf),
                     "[mapPAToVA] FATAL: slotIndex %d out of range [0,%d)",
                     (int)slotIndex, MAX_OPERAND_SLOTS);
    hexagon_print_emit_checked(buf, sizeof(buf), w, hexagon_print_emit_dsp);
    hexagon_print_backtrace_dsp("mapPAToVA:slotIndex");
    __builtin_trap();
  }

  int slot = (int)slotIndex;

  // A cached mapping is valid only when both its fd and byte extent match.
  // simpleExtendVA reuses slots across calls whose memref shapes differ.
  if (g_slots[slot].backend == SLOT_HAPMAP && g_slots[slot].mapped &&
      g_slots[slot].mapped_fd == fd &&
      g_slots[slot].mapped_len == (size_t)nbytes) {
    return (void *)(uintptr_t)g_slots[slot].reserved_va;
  }
  if (g_slots[slot].backend == SLOT_MMAP2 && g_slots[slot].mmap2_va &&
      g_slots[slot].mapped_fd == fd &&
      g_slots[slot].mmap2_len == (size_t)nbytes) {
    return g_slots[slot].mmap2_va;
  }

  // Grow a HAPMAP reservation when a later live mapping needs more capacity.
  // The old reservation must be released before changing backends, otherwise
  // a failed HAP_MEM_MAP leaks a DSP VA range.
  if (g_slots[slot].backend == SLOT_HAPMAP &&
      (size_t)nbytes > g_slots[slot].reserved_len) {
    unmap_hapmap(slot);
    unreserve_hapmap(slot);
    g_slots[slot].backend = SLOT_UNINIT;
  }

  // On first use, decide which backend to use for this slot.
  if (g_slots[slot].backend == SLOT_UNINIT) {
    // Try HAP_RESERVE_VA first (works for HAP-registered near-DDR fds).
    HAP_mem_req_payload_t r;
    memset(&r, 0, sizeof(r));
    r.request_id = HAP_RESERVE_VA;
    r.reserve.len = (size_t)nbytes;
    r.reserve.prot = HAP_PROT_READ | HAP_PROT_WRITE | HAP_MEM_CACHE_WRITEBACK;
    r.reserve.flags = 0;
    r.reserve.dsp_va = 0;
    int ret = HAP_mem_request(&r);
    if (ret == 0 && r.reserve.dsp_va != 0 && r.reserve.dsp_va != UINT64_MAX) {
      g_slots[slot].backend = SLOT_HAPMAP;
      g_slots[slot].reserved_va = r.reserve.dsp_va;
      g_slots[slot].reserved_len = (size_t)nbytes;
      g_slots[slot].mapped = 0;
    } else {
      // Fall back to HAP_mmap2 (works with rpcmem/extended-VA fds).
      g_slots[slot].backend = SLOT_MMAP2;
    }
  }

  void *va = nullptr;
  if (g_slots[slot].backend == SLOT_HAPMAP) {
    va = map_hapmap(slot, (int)fd, (size_t)nbytes);
    if (!va) {
      // HAP_MEM_MAP failed — fd may be rpcmem, try mmap2 fallback.
      char buf[256];
      int w = snprintf(
          buf, sizeof(buf),
          "[mapPAToVA] HAP_MEM_MAP failed slot=%d fd=%d, falling back to mmap2",
          slot, (int)fd);
      hexagon_print_emit_checked(buf, sizeof(buf), w, hexagon_print_emit_dsp);
      unmap_hapmap(slot);
      unreserve_hapmap(slot);
      g_slots[slot].backend = SLOT_MMAP2;
      va = map_mmap2(slot, (int)fd, (size_t)nbytes);
    }
  } else {
    va = map_mmap2(slot, (int)fd, (size_t)nbytes);
  }

  if (!va) {
    char buf[256];
    int w = snprintf(buf, sizeof(buf),
                     "[mapPAToVA] FATAL: mapping failed slot=%d fd=%d "
                     "nbytes=%lld — aborting",
                     slot, (int)fd, (long long)nbytes);
    hexagon_print_emit_checked(buf, sizeof(buf), w, hexagon_print_emit_dsp);
    hexagon_print_backtrace_dsp("mapPAToVA:mappingFailed");
    __builtin_trap();
  }
  print_slot_stats("after-map");
  return va;
}

/// Unmap the currently-mapped tile from each active slot window.
/// The VA reservations stay intact (mapPAToVA_dsp can reuse them).
/// Call after the kernel returns to free N × TILE_BYTES of DSP VA before
/// any post-kernel work (e.g. verification) that needs HAP_RESERVE_VA.
void unmapAllSlots_dsp() {
  if (!g_init)
    return;
  for (int i = 0; i < MAX_OPERAND_SLOTS; i++) {
    if (g_slots[i].backend == SLOT_HAPMAP && g_slots[i].mapped) {
      unmap_hapmap(i);
    } else if (g_slots[i].backend == SLOT_MMAP2 && g_slots[i].mmap2_va) {
      HAP_munmap2(g_slots[i].mmap2_va, g_slots[i].mmap2_len);
      g_slots[i].mmap2_va = nullptr;
      g_slots[i].mmap2_len = 0;
      g_slots[i].mapped_fd = -1;
      g_slots[i].mapped_len = 0;
    }
  }
}

/// Unmap and unreserve one operand slot, making it available for a different
/// live buffer without retaining the previous buffer's VA capacity.
void releaseSlot_dsp(int32_t slotIndex) {
  init_slots();
  if (slotIndex < 0 || slotIndex >= MAX_OPERAND_SLOTS) {
    char buf[256];
    int w = snprintf(buf, sizeof(buf),
                     "[releaseSlot] FATAL: slotIndex %d out of range [0,%d)",
                     (int)slotIndex, MAX_OPERAND_SLOTS);
    hexagon_print_emit_checked(buf, sizeof(buf), w, hexagon_print_emit_dsp);
    hexagon_print_backtrace_dsp("releaseSlot:slotIndex");
    __builtin_trap();
  }
  release_slot((int)slotIndex);
}

/// Unmap and unreserve all active slot windows, resetting them to UNINIT.
/// Call before any post-kernel work that needs HAP_RESERVE_VA (e.g. output
/// dump).
void releaseAllSlots_dsp() {
  if (!g_init)
    return;
  for (int i = 0; i < MAX_OPERAND_SLOTS; i++)
    release_slot(i);
}

} // extern "C"

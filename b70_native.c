// b70_native.c - Native C bare-metal Intel Arc Pro B70 runtime over Chestnut ASM2464 USB4 (macOS arm64).
// v2: Async libusb command batching (tgusb.c protocol), 0xF0 mode-0 pokes/reads, 2x256 KiB pipelined
//     MI_SEMAPHORE_WAIT SRAM H2D (~600 MB/s), CQ-triggered 0xF2|0x8000 SRAM D2H (~700 MB/s),
//     and Pre-Recorded VRAM Batch Buffers (zero BB/IND upload per inference step!).

#include "b70_native.h"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/time.h>

// Minimal libusb-1.0 ABI (matches libusb 1.0.2x on macOS arm64)
typedef void libusb_context;
typedef void libusb_device;
typedef void libusb_device_handle;

struct libusb_device_descriptor {
  uint8_t  bLength, bDescriptorType;
  uint16_t bcdUSB;
  uint8_t  bDeviceClass, bDeviceSubClass, bDeviceProtocol, bMaxPacketSize0;
  uint16_t idVendor, idProduct, bcdDevice;
  uint8_t  iManufacturer, iProduct, iSerialNumber, bNumConfigurations;
};

struct libusb_transfer {
  libusb_device_handle *dev_handle;
  uint8_t flags;
  unsigned char endpoint;
  unsigned char type;
  unsigned int timeout;
  int status;
  int length;
  int actual_length;
  void (*callback)(struct libusb_transfer *);
  void *user_data;
  unsigned char *buffer;
  int num_iso_packets;
};

static int     (*p_init)(libusb_context **);
static void    (*p_exit)(libusb_context *);
static ssize_t (*p_get_dev_list)(libusb_context *, libusb_device ***);
static void    (*p_free_dev_list)(libusb_device **, int);
static int     (*p_get_dev_desc)(libusb_device *, struct libusb_device_descriptor *);
static int     (*p_open)(libusb_device *, libusb_device_handle **);
static void    (*p_close)(libusb_device_handle *);
static int     (*p_kernel_active)(libusb_device_handle *, int);
static int     (*p_detach_kernel)(libusb_device_handle *, int);
static int     (*p_reset_dev)(libusb_device_handle *);
static int     (*p_set_cfg)(libusb_device_handle *, int);
static int     (*p_claim_if)(libusb_device_handle *, int);
static int     (*p_set_alt)(libusb_device_handle *, int, int);
static int     (*p_ctrl_xfer)(libusb_device_handle *, uint8_t, uint8_t, uint16_t, uint16_t, unsigned char *, uint16_t, unsigned int);
static int     (*p_bulk_xfer)(libusb_device_handle *, unsigned char, unsigned char *, int, int *, unsigned int);
static struct libusb_transfer *(*p_alloc_xfer)(int);
static int     (*p_submit_xfer)(struct libusb_transfer *);
static int     (*p_handle_events)(libusb_context *, struct timeval *);

static double now_sec(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

#define BAR0          (32ULL << 30)
#define BAR2          (64ULL << 30)
#define VRAM_SIZE     (32ULL << 30)
#define VRAM_USABLE   (VRAM_SIZE - (8ULL << 20))
#define CCS0          0x1A000ULL
#define GSM           (8ULL << 20)
#define PAGE          4096ULL
#define PPGTT_UC      ((1ULL << 3) | (1ULL << 4))
#define PPGTT_WB      0ULL

// Full 512 KiB ASM2464 SRAM (32 slots x 16 KiB) + Completion Queue Doorbell (0x82200C)!
#define SRAM_SLOT_SZ  0x4000ULL
#define SRAM_PHYS_0   0x200000ULL
#define SRAM_PHYS_1   0x240000ULL
#define SRAM_HALF     0x40000ULL                 // 256 KiB = 16 slots
#define SRAM_FULL     0x80000ULL                 // 512 KiB = 32 slots (contiguous SRAM_VA_0..SRAM_VA_1)
#define SRAM_CHUNK    (SRAM_HALF - 512ULL)       // 261,632 B payload + 512 B tail (sentinel at end-4)
#define CQ_PHYS_PAGE  0x822000ULL                // CQ doorbell at +0x00C (0x82200C)

#define SRAM_VA_0     0x0800000000ULL
#define SRAM_VA_1     (SRAM_VA_0 + SRAM_HALF)
#define CQ_VA_PAGE    (SRAM_VA_0 + 2ULL * SRAM_HALF)
#define CQ_DOORBELL_VA (CQ_VA_PAGE + 0x00CULL)

#define BB_MAX_DW     (131072)
#define IND_MAX_B     (1048576)
#define MAX_USB_OPS   32
#define PT_HT_CAP     16384

// Hash table for PPGTT page table cache
typedef struct {
  uint64_t key;
  uint64_t vram;
  uint8_t  level;
  uint8_t  used;
} PtEntry;

struct B70Ctx {
  void *dl;
  libusb_context *uctx;
  libusb_device_handle *uh;

  // Async libusb executor (tgusb.c protocol, g_fence = 11: bit0=ctrl-after-bulk, bit1=arm-to-bulk, bit3=hdr-to-bulk)
  struct libusb_transfer *ux[MAX_USB_OPS];
  uint8_t  ucb[MAX_USB_OPS][8 + 16];
  volatile int u_inflight;
  int      u_nops;
  int      u_fence;

  uint64_t vram_next;
  uint64_t ggtt_next;
  uint64_t va_low;
  uint64_t va_high;
  uint32_t ctx_id;
  uint32_t seq;
  uint32_t h2d_sem_seq;
  uint32_t h2d_gate_seq;
  int      dss, eus_per_dss, max_threads;
  int      fast_submit; // 1 = patch only changed ring+HEAD/TAIL dwords via async pokes (no 1KB regs_template rewrite!)
  int      skip_d2h_fence; // 1 = skip redundant fence poll after CQ-triggered D2H bulk IN (saves ~7.5 ms/tok!)
  int      ring_fifo;      // 1 = persistent 16 KiB CCS0 Lite-Restore FIFO ring (eliminates Batch B->A fence waits!)
  uint32_t ring_tail;      // current ring tail byte offset (0..0x3FE0, step 32)
  uint32_t slot_bb_hi[512];// cached upper 32 bits of bb_va per ring slot
  uint32_t last_bb_hi;     // skip redundant bb_hi poke when upper 32 bits of bb_va unchanged!

  // PPGTT
  uint64_t pt_root;
  PtEntry *pt_ht;

  // CCS0 execlist context
  uint64_t ctx_vram, hwsp_vram, fence_vram, h2d_sem_vram;
  uint64_t ctx_ggtt, hwsp_ggtt, fence_ggtt, h2d_sem_ggtt;
  uint32_t regs_template[256];

  // Dynamic batch & indirect buffers (double buffered)
  B70Buf   bb_buf[2];
  B70Buf   ind_buf[2];
  uint32_t bb_slot_seq[2];
  int      bb_slot;
  int      h2d_bank;
  uint32_t h2d_bank_seq[2];

  // Permanent arenas for Pre-Recorded VRAM batches!
  B70Buf   rec_bb_arena;
  uint64_t rec_bb_off;
  B70Buf   rec_ind_arena; // in low VA (< 4 GiB) for IndirectDataStartAddress!
  uint64_t rec_ind_off;
  int      recording;
  uint64_t rec_ind_start;

  // CPU-side staging for current batch (extra BB_MAX_DW*4 tail so ind+bb pack into ONE contiguous SRAM DMA!)
  uint32_t bb_dw[BB_MAX_DW];
  uint32_t bb_len;
  uint8_t  ind_data[IND_MAX_B + BB_MAX_DW * 4 + 128];
  uint32_t ind_len;
  int      batch_walkers;
  uint64_t last_isa_va;

  // Copy kernel + pre-recorded double-buffered 256 KiB H2D & D2H batches!
  B70Kernel   copy_k;
  int         has_copy_k;
  B70Recorded h2d_rec[2];
  uint64_t    h2d_dst_vram[2]; // VRAM address of dst_va (arg1) inside recorded BB/IND
  uint64_t    h2d_nu4_vram[2]; // VRAM address of n_u4 (arg2) inside recorded BB/IND
  uint64_t    h2d_gx_vram[2];  // VRAM address of gx (ThreadGroupIDXDimension) inside recorded BB
  uint32_t    h2d_last_nu4[2];
  B70Recorded d2h_rec;
  uint64_t    d2h_src_vram;    // VRAM address of src_va (arg0) inside recorded BB/IND
  uint64_t    d2h_nu4_vram;    // VRAM address of n_u4 (arg2) inside recorded BB/IND
  uint64_t    d2h_gx_vram;     // VRAM address of gx (ThreadGroupIDXDimension) inside recorded BB
  uint32_t    d2h_last_nu4;

  // Bulk staging buffer (>= 256 KiB)
  uint8_t *bulk_stage;
};

static uint32_t xe2_pat(uint32_t np, uint32_t comp, uint32_t clos, uint32_t l3, uint32_t l4, uint32_t coh) {
  return (np << 10) | (comp << 9) | (clos << 6) | (l3 << 4) | (l4 << 2) | coh;
}

// ============================================================================
// Async libusb executor (adapted directly from proven tgusb.c!)
// ============================================================================
static void u_cb(struct libusb_transfer *t) {
  B70Ctx *c = (B70Ctx *)t->user_data;
  c->u_inflight--;
}

static void u_begin(B70Ctx *c) {
  c->u_nops = 0;
  c->u_inflight = 0;
}

static int u_drain(B70Ctx *c, double timeout_ms) {
  double t0 = now_sec() * 1e3;
  while (c->u_inflight > 0) {
    struct timeval tv = {0, 100000};
    p_handle_events(c->uctx, &tv);
    if (now_sec() * 1e3 - t0 > timeout_ms) return -2;
  }
  return 0;
}

static int u_ctrl(B70Ctx *c, uint8_t bm, uint8_t req, uint16_t wv, uint16_t wi, const void *data, int len) {
  if (c->u_nops >= MAX_USB_OPS || len > 16) return -9;
  struct libusb_transfer *t = c->ux[c->u_nops];
  uint8_t *b = c->ucb[c->u_nops];
  b[0] = bm; b[1] = req;
  memcpy(b + 2, &wv, 2);
  memcpy(b + 4, &wi, 2);
  uint16_t l = (uint16_t)len;
  memcpy(b + 6, &l, 2);
  if (data && len) memcpy(b + 8, data, (size_t)len);
  t->dev_handle = c->uh;
  t->flags = 0; t->endpoint = 0; t->type = 0;
  t->timeout = 5000; t->status = -1;
  t->length = 8 + len; t->actual_length = 0;
  t->callback = u_cb; t->user_data = c;
  t->buffer = b; t->num_iso_packets = 0;
  c->u_nops++; c->u_inflight++;
  if (p_submit_xfer(t)) { c->u_inflight--; c->u_nops--; return -1; }
  return 0;
}

static int u_bulk(B70Ctx *c, unsigned char ep, void *data, int len, unsigned timeout_ms) {
  if (c->u_nops >= MAX_USB_OPS) return -9;
  struct libusb_transfer *t = c->ux[c->u_nops];
  t->dev_handle = c->uh;
  t->flags = 0; t->endpoint = ep; t->type = 2;
  t->timeout = timeout_ms; t->status = -1;
  t->length = len; t->actual_length = 0;
  t->callback = u_cb; t->user_data = c;
  t->buffer = (unsigned char *)data; t->num_iso_packets = 0;
  c->u_nops++; c->u_inflight++;
  if (p_submit_xfer(t)) { c->u_inflight--; c->u_nops--; return -1; }
  return 0;
}

static int u_finish(B70Ctx *c, int rc, double timeout_ms) {
  if (u_drain(c, timeout_ms)) return rc ? rc : -2;
  for (int i = 0; i < c->u_nops; ++i) {
    if (c->ux[i]->status != 0) return -3 - 10 * c->ux[i]->status;
    if (c->ux[i]->type == 2 && c->ux[i]->actual_length != c->ux[i]->length) return -4;
  }
  return rc;
}

static void pack_f0(uint64_t addr, uint32_t val, uint8_t *d) {
  uint32_t w[3] = {(uint32_t)addr, (uint32_t)(addr >> 32), val};
  memcpy(d, w, 12);
}

static int u_poke(B70Ctx *c, uint64_t addr, uint32_t val) {
  uint8_t d[12];
  pack_f0(addr, val, d);
  uint16_t wv = (uint16_t)(((addr >> 32) ? 0x60 : 0x40) | 0x0F00);
  return u_ctrl(c, 0x40, 0xF0, wv, 0, d, 12);
}

static int u_stream_hdr(B70Ctx *c, uint64_t addr, uint32_t dwords, int write) {
  uint8_t d[12];
  pack_f0(addr, dwords, d);
  uint16_t wv = (uint16_t)((write ? ((addr >> 32) ? 0x60 : 0x40) : ((addr >> 32) ? 0x20 : 0x00)) | 0x0F00);
  int rc = u_ctrl(c, 0x40, 0xF0, wv, write ? 1 : 2, d, 12);
  if (!rc && (c->u_fence & 8) && u_drain(c, 6000)) return -2;
  return rc;
}

static int u_read32_q(B70Ctx *c, uint64_t addr) {
  uint8_t d[12];
  pack_f0(addr, 0, d);
  uint16_t wv = (uint16_t)(((addr >> 32) ? 0x20 : 0x00) | 0x0F00);
  int rc = u_ctrl(c, 0x40, 0xF0, wv, 0, d, 12);
  if (rc) return rc;
  return u_ctrl(c, 0xC0, 0xF0, 0, 0, NULL, 8);
}

static int u_read32_res(B70Ctx *c, int op, uint32_t *val) {
  const uint8_t *r = c->ucb[op + 1] + 8;
  if (r[7] != 0 || ((r[4] >> 5) & 7) != 0) return -20 - r[7];
  uint32_t v;
  memcpy(&v, r, 4);
  *val = v;
  return 0;
}

static int usb_poke_sync(B70Ctx *c, uint64_t addr, uint32_t val) {
  u_begin(c);
  int rc = u_poke(c, addr, val);
  return u_finish(c, rc, 6000);
}

static int usb_read32_sync(B70Ctx *c, uint64_t addr, uint32_t *val) {
  for (int tries = 0; tries < 11; ++tries) {
    u_begin(c);
    int rc = u_read32_q(c, addr);
    if (rc) { u_finish(c, rc, 6000); return rc; }
    rc = u_finish(c, 0, 6000);
    if (rc) return rc;
    if (u_read32_res(c, 0, val) == 0) return 0;
    struct timespec ts = {0, 500000};
    nanosleep(&ts, NULL);
  }
  return -21;
}

// --- Low-level BAR2 PCIe stream transfers ---
static int pcie_mem_write(B70Ctx *c, uint64_t addr, const void *data, size_t len) {
  if (!len) return 0;
  if (len == 4 && (addr & 3ULL) == 0) {
    uint32_t v; memcpy(&v, data, 4);
    return usb_poke_sync(c, addr, v);
  }
  size_t pad = (len + 3) & ~3ULL;
  const uint8_t *src = (const uint8_t *)data;
  uint8_t *tmp = NULL;
  if (pad != len) { tmp = (uint8_t *)calloc(1, pad); memcpy(tmp, data, len); src = tmp; }
  const size_t CHUNK = 0x10000;
  int ret = 0;
  for (size_t off = 0; off < pad; off += CHUNK) {
    size_t n = (pad - off < CHUNK) ? (pad - off) : CHUNK;
    u_begin(c);
    int rc = u_stream_hdr(c, addr + off, (uint32_t)(n / 4), 1);
    if (!rc) rc = u_bulk(c, 0x02, (void *)(src + off), (int)n, 5000);
    if (u_finish(c, rc, 6000) != 0) { ret = -1; break; }
  }
  free(tmp);
  return ret;
}

static int pcie_mem_read(B70Ctx *c, uint64_t addr, void *out, size_t len) {
  if (!len) return 0;
  if (len == 4 && (addr & 3ULL) == 0) {
    uint32_t v = 0;
    if (usb_read32_sync(c, addr, &v) != 0) return -1;
    memcpy(out, &v, 4);
    return 0;
  }
  size_t pad = (len + 3) & ~3ULL;
  uint8_t *dst = (uint8_t *)out;
  uint8_t *tmp = NULL;
  if (pad != len) { tmp = (uint8_t *)malloc(pad); dst = tmp; }
  const size_t CHUNK = 0x10000;
  int ret = 0;
  for (size_t off = 0; off < pad; off += CHUNK) {
    size_t n = (pad - off < CHUNK) ? (pad - off) : CHUNK;
    u_begin(c);
    int rc = u_stream_hdr(c, addr + off, (uint32_t)(n / 4), 0);
    if (!rc) rc = u_bulk(c, 0x81, dst + off, (int)n, 30000);
    if (u_finish(c, rc, 30000) != 0) { ret = -1; break; }
  }
  if (tmp) { if (ret == 0) memcpy(out, tmp, len); free(tmp); }
  return ret;
}

uint32_t b70_mmio_rd(B70Ctx *c, uint64_t off) {
  uint32_t v = 0;
  usb_read32_sync(c, BAR0 + off, &v);
  return v;
}

void b70_mmio_wr(B70Ctx *c, uint64_t off, uint32_t v) {
  usb_poke_sync(c, BAR0 + off, v);
}

int b70_vpoke32(B70Ctx *c, uint64_t vram_addr, uint32_t val) {
  return usb_poke_sync(c, BAR2 + vram_addr, val);
}

static uint32_t mmio_rd(B70Ctx *c, uint64_t off) { return b70_mmio_rd(c, off); }
static void mmio_wr(B70Ctx *c, uint64_t off, uint32_t v) { b70_mmio_wr(c, off, v); }

int b70_vwrite(B70Ctx *c, uint64_t vram_addr, const void *data, size_t len) {
  return pcie_mem_write(c, BAR2 + vram_addr, data, len);
}

int b70_vread(B70Ctx *c, uint64_t vram_addr, void *out, size_t len) {
  return pcie_mem_read(c, BAR2 + vram_addr, out, len);
}

static uint32_t vram_rd32(B70Ctx *c, uint64_t vram_addr) {
  uint32_t v = 0;
  usb_read32_sync(c, BAR2 + vram_addr, &v);
  return v;
}

uint64_t b70_sram_va(int half_idx) {
  return (half_idx == 0) ? SRAM_VA_0 : SRAM_VA_1;
}

uint64_t b70_cq_va(void) {
  return CQ_DOORBELL_VA;
}

int b70_sram_write(B70Ctx *c, int slot_start, const void *buf, size_t len) {
  size_t pad = (len + 511ULL) & ~511ULL;
  if (pad == 0) pad = 512;
  uint8_t *src = (uint8_t *)buf;
  if (pad != len) {
    memcpy(c->bulk_stage, buf, len);
    memset(c->bulk_stage + len, 0, pad - len);
    src = c->bulk_stage;
  }
  uint16_t nsec = (uint16_t)(pad / 512ULL);
  uint16_t nslots = (uint16_t)((pad + SRAM_SLOT_SZ - 1ULL) / SRAM_SLOT_SZ);
  uint16_t idx = (uint16_t)((slot_start & 0xFF) | (nslots << 8));
  u_begin(c);
  int rc = u_ctrl(c, 0x40, 0xF2, nsec, idx, NULL, 0);
  if (!rc && (c->u_fence & 2)) rc = u_drain(c, 6000);
  if (!rc) rc = u_bulk(c, 0x02, src, (int)pad, 5000);
  return u_finish(c, rc, 6000);
}

// --- VRAM / GGTT / PPGTT ---
static uint64_t vram_alloc(B70Ctx *c, uint64_t size, uint64_t align) {
  uint64_t a = (c->vram_next + align - 1) & ~(align - 1);
  if (a + size > VRAM_USABLE) {
    fprintf(stderr, "b70_native: VRAM exhausted! need %#llx > %#llx\n",
            (unsigned long long)(a + size), (unsigned long long)VRAM_USABLE);
    return 0;
  }
  c->vram_next = a + size;
  return a;
}

static uint64_t ggtt_map(B70Ctx *c, uint64_t vram, uint64_t size, uint32_t pat) {
  uint64_t ga = c->ggtt_next;
  uint64_t npg = (size + PAGE - 1) / PAGE;
  c->ggtt_next += npg * PAGE;
  uint64_t *ptes = (uint64_t *)malloc(npg * 8);
  uint64_t pbits = 1ULL | 2ULL | ((uint64_t)(pat & 1) << 52) | ((uint64_t)((pat >> 1) & 1) << 53);
  for (uint64_t i = 0; i < npg; ++i) ptes[i] = (vram + i * PAGE) | pbits;
  pcie_mem_write(c, BAR0 + GSM + (ga >> 12) * 8, ptes, npg * 8);
  free(ptes);
  (void)mmio_rd(c, 0x1901F8);
  mmio_wr(c, 0xCF80, 1u << 6);
  mmio_wr(c, 0xCF7C, 1u);
  return ga;
}

static uint64_t pt_hash(uint8_t level, uint64_t key) {
  uint64_t h = (key * 11400714819323198485ULL) ^ ((uint64_t)level * 0x9e3779b97f4a7c15ULL);
  return h & (PT_HT_CAP - 1);
}

static uint64_t pt_get(B70Ctx *c, uint8_t level, uint64_t key, int *found) {
  uint64_t slot = pt_hash(level, key);
  for (int i = 0; i < PT_HT_CAP; ++i) {
    PtEntry *e = &c->pt_ht[(slot + i) & (PT_HT_CAP - 1)];
    if (!e->used) { *found = 0; return 0; }
    if (e->level == level && e->key == key) { *found = 1; return e->vram; }
  }
  *found = 0;
  return 0;
}

static void pt_put(B70Ctx *c, uint8_t level, uint64_t key, uint64_t vram) {
  uint64_t slot = pt_hash(level, key);
  for (int i = 0; i < PT_HT_CAP; ++i) {
    PtEntry *e = &c->pt_ht[(slot + i) & (PT_HT_CAP - 1)];
    if (!e->used) { e->used = 1; e->level = level; e->key = key; e->vram = vram; return; }
  }
  fprintf(stderr, "b70_native: PT hash table full!\n");
}

static uint64_t pt_alloc_table(B70Ctx *c, uint8_t level, uint64_t key) {
  uint64_t a = vram_alloc(c, PAGE, PAGE);
  uint8_t zeros[PAGE];
  memset(zeros, 0, PAGE);
  b70_vwrite(c, a, zeros, PAGE);
  pt_put(c, level, key, a);
  return a;
}

static uint64_t pt_walk_to(B70Ctx *c, uint64_t va, int stop_level) {
  uint64_t parent = c->pt_root;
  for (int level = 4; level >= stop_level; --level) {
    uint64_t idx = (va >> (12 + 9 * level)) & 511ULL;
    uint64_t key = va >> (12 + 9 * level);
    int found = 0;
    uint64_t child = pt_get(c, (uint8_t)(level - 1), key, &found);
    if (!found) {
      child = pt_alloc_table(c, (uint8_t)(level - 1), key);
      uint64_t pde = child | 1ULL | 2ULL | PPGTT_UC;
      b70_vwrite(c, parent + idx * 8, &pde, 8);
    }
    parent = child;
  }
  return parent;
}

static void vm_map_4k(B70Ctx *c, uint64_t va, uint64_t phys, uint64_t size, int sysmem, int cached) {
  uint64_t pat = (cached && !sysmem) ? PPGTT_WB : PPGTT_UC;
  uint64_t lmem = sysmem ? 0ULL : (1ULL << 11);
  uint64_t ptes[512];
  uint64_t off = 0;
  while (off < size) {
    uint64_t cur_va = va + off;
    uint64_t leaf = pt_walk_to(c, cur_va, 1);
    uint64_t start_idx = (cur_va >> 12) & 511ULL;
    uint64_t max_in_leaf = 512ULL - start_idx;
    uint64_t rem_pages = (size - off) / PAGE;
    uint64_t cnt = (rem_pages < max_in_leaf) ? rem_pages : max_in_leaf;
    for (uint64_t j = 0; j < cnt; ++j) {
      ptes[j] = (phys + off + j * PAGE) | 1ULL | 2ULL | pat | lmem;
    }
    b70_vwrite(c, leaf + start_idx * 8, ptes, cnt * 8);
    off += cnt * PAGE;
  }
}

static void vm_map_2m(B70Ctx *c, uint64_t va, uint64_t vram, uint64_t size, int cached) {
  uint64_t pat = cached ? PPGTT_WB : PPGTT_UC;
  uint64_t pdes[512];
  uint64_t off = 0;
  const uint64_t STEP = 2ULL << 20;
  while (off < size) {
    uint64_t cur_va = va + off;
    uint64_t tbl = pt_walk_to(c, cur_va, 2);
    uint64_t start_idx = (cur_va >> 21) & 511ULL;
    uint64_t max_in_tbl = 512ULL - start_idx;
    uint64_t rem = (size - off) / STEP;
    uint64_t cnt = (rem < max_in_tbl) ? rem : max_in_tbl;
    for (uint64_t j = 0; j < cnt; ++j) {
      pdes[j] = (vram + off + j * STEP) | 1ULL | 2ULL | (1ULL << 7) | (1ULL << 11) | pat;
    }
    b70_vwrite(c, tbl + start_idx * 8, pdes, cnt * 8);
    off += cnt * STEP;
  }
}

// --- Xe2 Command Packing ---
static void put_bits(uint32_t *dw, int lo, int hi, uint64_t v) {
  for (int b = lo / 32; b <= hi / 32; ++b) {
    int shift = lo - 32 * b;
    if (shift >= 0) dw[b] |= (uint32_t)(v << shift);
    else            dw[b] |= (uint32_t)(v >> (-shift));
  }
}

static void emit_pipe_control(B70Ctx *c, int cs_stall, int inv_all, int flush_lsc) {
  uint32_t *dw = &c->bb_dw[c->bb_len];
  memset(dw, 0, 6 * 4);
  put_bits(dw, 0, 7, 4);
  put_bits(dw, 16, 23, 0);
  put_bits(dw, 24, 26, 2);
  put_bits(dw, 27, 28, 3);
  put_bits(dw, 29, 31, 3);
  if (cs_stall) put_bits(dw, 52, 52, 1);
  if (inv_all) {
    put_bits(dw, 34, 34, 1);
    put_bits(dw, 35, 35, 1);
    put_bits(dw, 42, 42, 1);
    put_bits(dw, 43, 43, 1);
  }
  if (flush_lsc) {
    put_bits(dw, 9, 9, 1);
    put_bits(dw, 11, 11, 1);
  }
  c->bb_len += 6;
}

static void emit_sba(B70Ctx *c, uint64_t isa_va, int full, uint32_t mocs, uint32_t l1) {
  uint32_t *dw = &c->bb_dw[c->bb_len];
  memset(dw, 0, 22 * 4);
  put_bits(dw, 0, 7, 20);
  put_bits(dw, 16, 23, 1);
  put_bits(dw, 24, 26, 1);
  put_bits(dw, 27, 28, 0);
  put_bits(dw, 29, 31, 3);
  if (full) {
    put_bits(dw, 32, 32, 1);
    put_bits(dw, 36, 42, mocs);
    put_bits(dw, 112, 118, mocs);
    put_bits(dw, 119, 121, l1);
    put_bits(dw, 256, 256, 1);
    put_bits(dw, 260, 266, mocs);
    put_bits(dw, 384, 384, 1);
    put_bits(dw, 396, 415, 0xFFFFF);
    put_bits(dw, 448, 448, 1);
    put_bits(dw, 460, 479, 0xFFFFF);
  }
  put_bits(dw, 320, 320, 1);
  put_bits(dw, 324, 330, mocs);
  put_bits(dw, 332, 383, isa_va >> 12);
  put_bits(dw, 480, 480, 1);
  put_bits(dw, 492, 511, 0xFFFFF);
  c->bb_len += 22;
}

static void emit_cfe_state(B70Ctx *c) {
  uint32_t *dw = &c->bb_dw[c->bb_len];
  memset(dw, 0, 6 * 4);
  put_bits(dw, 0, 7, 4);
  put_bits(dw, 18, 23, 0);
  put_bits(dw, 24, 26, 2);
  put_bits(dw, 27, 28, 2);
  put_bits(dw, 29, 31, 3);
  put_bits(dw, 112, 127, (uint64_t)c->max_threads);
  c->bb_len += 6;
}

static void emit_mi_store_imm_ppgtt(B70Ctx *c, uint64_t va, uint32_t val) {
  uint32_t *dw = &c->bb_dw[c->bb_len];
  dw[0] = (0x20u << 23) | 2u; // MI_STORE_DATA_IMM, PPGTT (bit22=0), DWordLength=2 (4 dwords total)
  dw[1] = (uint32_t)(va & 0xFFFFFFFFULL);
  dw[2] = (uint32_t)(va >> 32);
  dw[3] = val;
  c->bb_len += 4;
}

static void emit_mi_store_imm_ggtt(B70Ctx *c, uint32_t ggtt_addr, uint32_t val) {
  uint32_t *dw = &c->bb_dw[c->bb_len];
  dw[0] = (0x20u << 23) | (1u << 22) | 2u; // UseGlobalGTT=1
  dw[1] = ggtt_addr;
  dw[2] = 0u;
  dw[3] = val;
  c->bb_len += 4;
}

static void emit_mi_sem_wait_eq_ppgtt(B70Ctx *c, uint64_t va, uint32_t val) {
  uint32_t *dw = &c->bb_dw[c->bb_len];
  // MI_SEMAPHORE_WAIT: opcode=0x1C, PPGTT (bit22=0), POLL (bit15=1), SAD_EQ_SDD (4<<12), DWordLength=3 (5 dwords total)
  dw[0] = (0x1Cu << 23) | (1u << 15) | (4u << 12) | 3u;
  dw[1] = val;
  dw[2] = (uint32_t)(va & 0xFFFFFFFFULL);
  dw[3] = (uint32_t)(va >> 32);
  dw[4] = 0u;
  c->bb_len += 5;
}

static void emit_bb_end(B70Ctx *c) {
  c->bb_dw[c->bb_len++] = (10u << 23);
  if (c->bb_len & 1u) c->bb_dw[c->bb_len++] = 0;
}

// --- GT init ---
static int forcewake(B70Ctx *c) {
  const uint64_t reqs[2] = {0xA188, 0xA278};
  const uint64_t acks[2] = {0xDFC,  0xD84};
  for (int i = 0; i < 2; ++i) {
    mmio_wr(c, reqs[i], 0x00010001u);
    double t0 = now_sec();
    while (!(mmio_rd(c, acks[i]) & 1u)) {
      if (now_sec() - t0 > 2.0) return -1;
    }
  }
  return 0;
}

static int gt_reset_and_init(B70Ctx *c) {
  mmio_wr(c, 0x941C, 1u);
  double t0 = now_sec();
  while (mmio_rd(c, 0x941C) & 1u) {
    if (now_sec() - t0 > 5.0) return -1;
  }
  if (forcewake(c)) return -2;
  t0 = now_sec();
  while ((mmio_rd(c, 0xFD0) & 1u) != 1u) {
    if (now_sec() - t0 > 1.0) return -3;
  }
  static const uint32_t pat_vals[32] = {
    (0<<10)|(0<<9)|(0<<6)|(0<<4)|(3<<2)|0, (0<<10)|(0<<9)|(0<<6)|(0<<4)|(3<<2)|2,
    (0<<10)|(0<<9)|(0<<6)|(0<<4)|(3<<2)|3, (0<<10)|(0<<9)|(0<<6)|(3<<4)|(3<<2)|0,
    (0<<10)|(0<<9)|(0<<6)|(3<<4)|(0<<2)|2, (0<<10)|(0<<9)|(0<<6)|(3<<4)|(0<<2)|2,
    (1<<10)|(0<<9)|(0<<6)|(1<<4)|(3<<2)|0, (0<<10)|(0<<9)|(0<<6)|(3<<4)|(0<<2)|3,
    (0<<10)|(0<<9)|(0<<6)|(3<<4)|(0<<2)|0, (0<<10)|(1<<9)|(0<<6)|(0<<4)|(3<<2)|0,
    (0<<10)|(1<<9)|(0<<6)|(3<<4)|(0<<2)|0, (1<<10)|(1<<9)|(0<<6)|(1<<4)|(3<<2)|0,
    (0<<10)|(1<<9)|(0<<6)|(3<<4)|(3<<2)|0, (0<<10)|(0<<9)|(0<<6)|(0<<4)|(0<<2)|0,
    (0<<10)|(1<<9)|(0<<6)|(0<<4)|(0<<2)|0, (1<<10)|(1<<9)|(0<<6)|(1<<4)|(1<<2)|0,
    0,0,0,0,
    (0<<10)|(0<<9)|(1<<6)|(0<<4)|(3<<2)|0, (0<<10)|(1<<9)|(1<<6)|(0<<4)|(3<<2)|0,
    (0<<10)|(0<<9)|(1<<6)|(0<<4)|(3<<2)|2, (0<<10)|(0<<9)|(1<<6)|(0<<4)|(3<<2)|3,
    (0<<10)|(0<<9)|(2<<6)|(0<<4)|(3<<2)|0, (0<<10)|(1<<9)|(2<<6)|(0<<4)|(3<<2)|0,
    (0<<10)|(0<<9)|(2<<6)|(0<<4)|(3<<2)|2, (0<<10)|(0<<9)|(2<<6)|(0<<4)|(3<<2)|3,
    (0<<10)|(0<<9)|(3<<6)|(0<<4)|(3<<2)|0, (0<<10)|(1<<9)|(3<<6)|(0<<4)|(3<<2)|0,
    (0<<10)|(0<<9)|(3<<6)|(0<<4)|(3<<2)|2, (0<<10)|(0<<9)|(3<<6)|(0<<4)|(3<<2)|3,
  };
  for (int i = 0; i < 32; ++i) {
    uint64_t off = (i < 8) ? (0x4800ULL + 4 * i) : (0x4848ULL + 4 * (i - 8));
    mmio_wr(c, off, pat_vals[i]);
  }
  mmio_wr(c, 0x47FC, xe2_pat(0, 0, 0, 0, 3, 3));
  mmio_wr(c, 0x4820, xe2_pat(0, 0, 0, 0, 3, 0));
  static const uint32_t mocs_tbl[5] = {0x00C, 0x10C, 0x130, 0x13C, 0x100};
  for (int i = 0; i < 16; ++i) mmio_wr(c, 0x4000ULL + 4 * i, i < 5 ? mocs_tbl[i] : mocs_tbl[4]);
  mmio_wr(c, 0xFD0, 1u);
  mmio_wr(c, 0x14800, 0x00010001u);
  mmio_wr(c, 0x14804, 0x0FFF0000u);
  mmio_wr(c, CCS0 + 0xC4, (0x3F3Eu << 16) | 0x610u);
  mmio_wr(c, CCS0 + 0x98, 0xFFFFFFFFu);
  mmio_wr(c, CCS0 + 0x29C, 0x00080008u);
  mmio_wr(c, CCS0 + 0xD4, 0xC080C080u);
  if (!(mmio_rd(c, 0x14800) & 1u) || mmio_rd(c, 0x4808) != 0xFu) return -4;
  return 0;
}

static void init_ctx_regs_template(B70Ctx *c) {
  memset(c->regs_template, 0, sizeof(c->regs_template));
  uint32_t *r = c->regs_template;
  static const uint32_t o1[15] = {0x244,0x34,0x30,0x38,0x3C,0x168,0x140,0x110,0x1C0,0x1C4,0x1C8,0x180,0x2B4,0x120,0x124};
  static const uint32_t o2[9]  = {0x3A8,0x3AC,0x108,0x284,0x280,0x27C,0x278,0x274,0x270};
  r[0x01] = 0x11000000u | (1u << 19) | (1u << 12) | (2 * 15 - 1);
  for (int k = 0; k < 15; ++k) r[0x01 + 1 + 2 * k] = (uint32_t)(CCS0 + o1[k]);
  r[0x21] = 0x11000000u | (1u << 19) | (1u << 12) | (2 * 9 - 1);
  for (int k = 0; k < 9; ++k)  r[0x21 + 1 + 2 * k] = (uint32_t)(CCS0 + o2[k]);
  r[0x34] = 0x05000001u;
  uint64_t root = c->pt_root | 1ULL | 2ULL | PPGTT_UC;
  r[0x03] = 0x00090009u;
  r[0x05] = 0;
  r[0x07] = 11 * 4;
  r[0x09] = (uint32_t)c->ctx_ggtt;
  r[0x0B] = 0x3001u;
  r[0x2F] = 1u;
  r[0x31] = (uint32_t)(root >> 32);
  r[0x33] = (uint32_t)(root & 0xFFFFFFFFULL);
}

B70Ctx *b70_open(const char *libusb_path, int reset_gt) {
  B70Ctx *c = (B70Ctx *)calloc(1, sizeof(B70Ctx));
  c->dl = dlopen(libusb_path, RTLD_NOW);
  if (!c->dl) { fprintf(stderr, "b70_native: dlopen(%s): %s\n", libusb_path, dlerror()); free(c); return NULL; }
  #define SYM(var, name) var = dlsym(c->dl, name); if (!var) { fprintf(stderr, "missing %s\n", name); free(c); return NULL; }
  SYM(p_init, "libusb_init");
  SYM(p_exit, "libusb_exit");
  SYM(p_get_dev_list, "libusb_get_device_list");
  SYM(p_free_dev_list, "libusb_free_device_list");
  SYM(p_get_dev_desc, "libusb_get_device_descriptor");
  SYM(p_open, "libusb_open");
  SYM(p_close, "libusb_close");
  SYM(p_kernel_active, "libusb_kernel_driver_active");
  SYM(p_detach_kernel, "libusb_detach_kernel_driver");
  SYM(p_reset_dev, "libusb_reset_device");
  SYM(p_set_cfg, "libusb_set_configuration");
  SYM(p_claim_if, "libusb_claim_interface");
  SYM(p_set_alt, "libusb_set_interface_alt_setting");
  SYM(p_ctrl_xfer, "libusb_control_transfer");
  SYM(p_bulk_xfer, "libusb_bulk_transfer");
  SYM(p_alloc_xfer, "libusb_alloc_transfer");
  SYM(p_submit_xfer, "libusb_submit_transfer");
  SYM(p_handle_events, "libusb_handle_events_timeout");
  #undef SYM

  if (p_init(&c->uctx) < 0) { free(c); return NULL; }
  libusb_device **devs = NULL;
  ssize_t n = p_get_dev_list(c->uctx, &devs);
  for (ssize_t i = 0; i < n; ++i) {
    struct libusb_device_descriptor dd;
    if (p_get_dev_desc(devs[i], &dd) == 0 &&
        ((dd.idVendor == 0x3801 && dd.idProduct == 0x0001) ||
         (dd.idVendor == 0xADD1 && dd.idProduct == 0x0001))) {
      for (int r = 0; r < 8; ++r) {
        if (p_open(devs[i], &c->uh) == 0) break;
        usleep(250000);
      }
      if (c->uh) break;
    }
  }
  p_free_dev_list(devs, 1);
  if (!c->uh) { fprintf(stderr, "b70_native: Chestnut USB device not found\n"); free(c); return NULL; }
  if (p_kernel_active(c->uh, 0) == 1) { p_detach_kernel(c->uh, 0); p_reset_dev(c->uh); }
  p_set_cfg(c->uh, 1);
  p_claim_if(c->uh, 0);
  p_set_alt(c->uh, 0, 0);

  c->u_fence = 11; // proven safe under load (tgusb.c)
  const char *fenv = getenv("B70_FAST_SUBMIT");
  c->fast_submit = (fenv && fenv[0] == '0') ? 0 : 1;
  const char *senv = getenv("B70_SKIP_D2H_FENCE");
  c->skip_d2h_fence = (senv && senv[0] == '0') ? 0 : 1;
  const char *renv = getenv("B70_RING_FIFO");
  c->ring_fifo = (renv && renv[0] == '0') ? 0 : 1;
  c->ring_tail = 0;
  c->last_bb_hi = 0xFFFFFFFFu;

  for (int i = 0; i < MAX_USB_OPS; ++i) c->ux[i] = p_alloc_xfer(0);
  c->bulk_stage = (uint8_t *)malloc(SRAM_FULL + 4096);

  c->vram_next = 64ULL << 20; // Reclaimed +960 MiB VRAM (+405 hot experts!) vs old 1 GiB start
  c->ggtt_next = 16ULL << 20;
  c->va_low    = 0x80000000ULL;
  c->va_high   = 0x1000000000ULL;
  c->pt_ht     = (PtEntry *)calloc(PT_HT_CAP, sizeof(PtEntry));

  if (reset_gt) {
    int rc = gt_reset_and_init(c);
    if (rc) { fprintf(stderr, "b70_native: gt_reset_and_init failed (%d)\n", rc); b70_close(c); return NULL; }
  } else {
    forcewake(c);
  }

  uint32_t g0 = mmio_rd(c, 0x913C) | mmio_rd(c, 0x9144);
  uint32_t g1 = mmio_rd(c, 0x9150) | mmio_rd(c, 0x9148);
  uint32_t g2 = mmio_rd(c, 0x9154) | mmio_rd(c, 0x914C);
  uint32_t eu_mask = mmio_rd(c, 0x9134) & 0xFFFFu;
  c->dss = __builtin_popcount(g0) + __builtin_popcount(g1) + __builtin_popcount(g2);
  c->eus_per_dss = __builtin_popcount(eu_mask);
  c->max_threads = c->dss * c->eus_per_dss * 8;
  fprintf(stderr, "b70_native: dss=%d eus=%d max_threads=%d fast_submit=%d (g0=%#x g1=%#x g2=%#x eu=%#x)\n",
          c->dss, c->eus_per_dss, c->max_threads, c->fast_submit, g0, g1, g2, eu_mask);

  c->pt_root = pt_alloc_table(c, 4, 0);

  c->ctx_vram     = vram_alloc(c, 0x8000, PAGE);
  c->hwsp_vram    = vram_alloc(c, PAGE, PAGE);
  c->fence_vram   = vram_alloc(c, PAGE, PAGE);
  c->h2d_sem_vram = vram_alloc(c, PAGE, PAGE);
  uint8_t *z = (uint8_t *)calloc(1, 0x8000);
  b70_vwrite(c, c->ctx_vram, z, 0x8000);
  b70_vwrite(c, c->hwsp_vram, z, PAGE);
  b70_vwrite(c, c->fence_vram, z, PAGE);
  b70_vwrite(c, c->h2d_sem_vram, z, PAGE);
  free(z);
  c->ctx_ggtt     = ggtt_map(c, c->ctx_vram, 0x8000, 3);
  c->hwsp_ggtt    = ggtt_map(c, c->hwsp_vram, PAGE, 3);
  c->fence_ggtt   = ggtt_map(c, c->fence_vram, PAGE, 3);
  c->h2d_sem_ggtt = ggtt_map(c, c->h2d_sem_vram, PAGE, 3);
  init_ctx_regs_template(c);

  // Write static LRC template, ring skeleton, WA page, and HWSP register ONCE!
  uint32_t wa = 0x05000000u;
  b70_vwrite(c, c->ctx_vram + 0x7000, &wa, 4);
  if (c->ring_fifo) c->regs_template[0x07] = 0; // initial TAIL=0 for persistent FIFO ring!
  b70_vwrite(c, c->ctx_vram + 0x5000, c->regs_template, sizeof(c->regs_template));
  if (c->ring_fifo) {
    // Pre-fill all 512 x 32B (16 KiB) ring slots with MI_BATCH_BUFFER_START + MI_STORE_DATA_IMM(fence) template!
    uint32_t *ring_all = (uint32_t *)calloc(512 * 8, 4);
    for (int s = 0; s < 512; ++s) {
      uint32_t *e = ring_all + s * 8;
      e[0] = 0x18800101u; // MI_BATCH_BUFFER_START (PPGTT, 2nd level)
      e[1] = 0u;          // bb_lo (patched on submit)
      e[2] = 0u;          // bb_hi (patched on change)
      e[3] = 0x10400002u; // MI_STORE_DATA_IMM (GGTT)
      e[4] = (uint32_t)c->fence_ggtt;
      e[5] = 0u;
      e[6] = 0u;          // seq (patched on submit)
      e[7] = 0u;          // MI_NOOP
      c->slot_bb_hi[s] = 0u;
    }
    b70_vwrite(c, c->ctx_vram, ring_all, 0x4000);
    free(ring_all);
  } else {
    uint32_t ring_init[11] = {
      0x04000001u, 0x18800101u, 0u, 0u, 0u,
      0x10400002u, (uint32_t)c->fence_ggtt, 0u, 0u, 0u, 0u
    };
    b70_vwrite(c, c->ctx_vram, ring_init, sizeof(ring_init));
  }
  mmio_wr(c, CCS0 + 0x80, (uint32_t)c->hwsp_ggtt);
  (void)mmio_rd(c, CCS0 + 0x80);

  // Dynamic batch & indirect buffers (ind_buf sized to hold IND_MAX_B + BB_MAX_DW*4 contiguously!)
  for (int i = 0; i < 2; ++i) {
    c->bb_buf[i] = b70_alloc(c, BB_MAX_DW * 4, 0, 0);
    uint64_t sz = (IND_MAX_B + BB_MAX_DW * 4 + 128 + PAGE - 1) & ~(PAGE - 1);
    uint64_t va = c->va_low; c->va_low += sz;
    uint64_t vr = vram_alloc(c, sz, PAGE);
    vm_map_4k(c, va, vr, sz, 0, 0);
    c->ind_buf[i] = (B70Buf){va, vr, sz};
  }

  // Permanent arenas for Pre-Recorded VRAM batches (16 MiB BB + 16 MiB low-VA IND for chained mega-batches!)
  c->rec_bb_arena = b70_alloc(c, 16ULL << 20, 0, 1);
  c->rec_bb_off = 0;
  // Pre-seed bb_hi of all 512 ring slots to rec_bb_arena.va >> 32 so recorded batches skip bb_hi pokes forever!
  if (c->ring_fifo) {
    uint32_t rhi = (uint32_t)(c->rec_bb_arena.va >> 32);
    uint32_t *ring_all = (uint32_t *)calloc(512 * 8, 4);
    for (int s = 0; s < 512; ++s) {
      uint32_t *e = ring_all + s * 8;
      e[0] = 0x18800101u;
      e[2] = rhi;
      e[3] = 0x10400002u;
      e[4] = (uint32_t)c->fence_ggtt;
      c->slot_bb_hi[s] = rhi;
    }
    b70_vwrite(c, c->ctx_vram, ring_all, 0x4000);
    free(ring_all);
  }
  {
    uint64_t sz = 16ULL << 20;
    uint64_t va = c->va_low; c->va_low += sz;
    uint64_t vr = vram_alloc(c, sz, PAGE);
    vm_map_4k(c, va, vr, sz, 0, 0);
    c->rec_ind_arena = (B70Buf){va, vr, sz};
    c->rec_ind_off = 0;
  }

  // Map FULL 512 KiB ASM2464 SRAM (slots 0..31) + Completion Queue Doorbell page (0x822000) as sysmem UC!
  vm_map_4k(c, SRAM_VA_0, SRAM_PHYS_0, SRAM_HALF, 1, 0);
  vm_map_4k(c, SRAM_VA_1, SRAM_PHYS_1, SRAM_HALF, 1, 0);
  vm_map_4k(c, CQ_VA_PAGE, CQ_PHYS_PAGE, PAGE, 1, 0);

  // Set stock GT operating frequency via RPNSWREQ (clamped safely to hardware RPn..RP0 from MTL_RP_CAP 0x138000!)
  // Default: 2400 MHz (or B70_CLK_MHZ env var; 0 = keep boot RPn 400 MHz). Restored to RPn in b70_close()!
  {
    uint32_t rp_cap = mmio_rd(c, 0x138000);
    uint32_t rp0 = rp_cap & 0xFFu;
    uint32_t rpn = (rp_cap >> 16) & 0xFFu;
    const char *cenv = getenv("B70_CLK_MHZ");
    int req_mhz = cenv ? atoi(cenv) : 2800;
    if (req_mhz > 0 && rp0 >= rpn && rp0 <= 200u) {
      uint32_t ratio = (uint32_t)((req_mhz * 3 + 25) / 50); // 16.667 MHz steps
      if (ratio > rp0) ratio = rp0;
      if (ratio < rpn) ratio = rpn;
      mmio_wr(c, 0x00A008, ratio << 23);
      usleep(20000);
      uint32_t ps = mmio_rd(c, 0x1381B4);
      uint32_t cagf = (ps >> 11) & 0x1FFu;
      fprintf(stderr, "b70_native: GT clock = %.0f MHz (req=%d MHz, RPn=%.0f..RP0=%.0f MHz, V=%.0f mV)\n",
              cagf * 50.0 / 3.0, req_mhz, rpn * 50.0 / 3.0, rp0 * 50.0 / 3.0, (ps & 0x7FFu) * 2.5);
    }
  }
  return c;
}

void b70_close(B70Ctx *c) {
  if (!c) return;
  if (c->uh) {
    // Return B70 cleanly to idle RPn (400 MHz) on close!
    mmio_wr(c, 0x00A008, 24u << 23);
    p_close(c->uh);
  }
  if (c->uctx) p_exit(c->uctx);
  free(c->pt_ht);
  free(c->bulk_stage);
  if (c->dl) dlclose(c->dl);
  free(c);
}

void b70_info(B70Ctx *c, int *dss, int *eus_per_dss, int *max_threads, uint64_t *vram_used, uint64_t *vram_usable) {
  if (dss) *dss = c->dss;
  if (eus_per_dss) *eus_per_dss = c->eus_per_dss;
  if (max_threads) *max_threads = c->max_threads;
  if (vram_used) *vram_used = c->vram_next;
  if (vram_usable) *vram_usable = VRAM_USABLE;
}

B70Buf b70_alloc(B70Ctx *c, uint64_t size, int cached, int large) {
  if (large) {
    const uint64_t A = 2ULL << 20;
    size = (size + A - 1) & ~(A - 1);
    uint64_t va = (c->va_high + A - 1) & ~(A - 1);
    c->va_high = va + size;
    uint64_t vram = vram_alloc(c, size, A);
    vm_map_2m(c, va, vram, size, cached);
    return (B70Buf){va, vram, size};
  }
  size = (size + PAGE - 1) & ~(PAGE - 1);
  uint64_t va = c->va_high;
  c->va_high += size;
  uint64_t vram = vram_alloc(c, size, PAGE);
  vm_map_4k(c, va, vram, size, 0, cached);
  return (B70Buf){va, vram, size};
}

int b70_register_kernel(B70Ctx *c, B70Kernel *k, const void *isa_bytes, size_t isa_len) {
  B70Buf b = b70_alloc(c, isa_len + 64, 1, 0);
  uint8_t *tmp = (uint8_t *)calloc(1, isa_len + 64);
  memcpy(tmp, isa_bytes, isa_len);
  int rc = b70_vwrite(c, b.vram, tmp, isa_len + 64);
  free(tmp);
  k->isa_va = b.va;
  return rc;
}

void b70_set_copy_kernel(B70Ctx *c, const B70Kernel *copy_k) {
  c->copy_k = *copy_k;
  c->has_copy_k = 1;
  // Pre-record 2 permanent copy_u4 batches (one per 256 KiB SRAM half) and record exact VRAM offsets of dst_va, n_u4, gx!
  for (int b = 0; b < 2; ++b) {
    uint64_t sram_va = (b == 0) ? SRAM_VA_0 : SRAM_VA_1;
    uint32_t nu4 = (uint32_t)(SRAM_HALF / 16ULL);
    uint64_t args[3] = {sram_va, 0ULL, (uint64_t)nu4};
    b70_batch_begin_record(c);
    uint64_t bb_base_vram = c->rec_bb_arena.vram + ((c->rec_bb_off + 63ULL) & ~63ULL);
    uint64_t ind_base_vram = c->rec_ind_arena.vram + c->rec_ind_start;
    b70_batch_dispatch(c, &c->copy_k, (nu4 + 255u) / 256u, 1, 1, 256, 1, 1, args, 3, 0);
    // Walker starts right after PIPE_CONTROL(6) + SBA(22) + PIPE_CONTROL(6) + CFE_STATE(6) = dword 40!
    uint32_t w_dw = 40;
    // ThreadGroupIDXDimension is at B + 192 = bit 224 = dword 7 of walker!
    c->h2d_gx_vram[b] = bb_base_vram + (uint64_t)(w_dw + 7) * 4ULL;
    // Find exact byte offset of arg1 (dst_va) and arg2 (n_u4) in inline data (walker dword 32..39) or indirect data!
    for (int i = 0; i < copy_k->n_payload; ++i) {
      const B70PayloadArg *a = &copy_k->payload[i];
      if (a->arg_type == 5 || a->arg_type == 6) {
        uint64_t vram_loc = (a->offset < copy_k->inline_size)
            ? (bb_base_vram + (uint64_t)(w_dw + 32) * 4ULL + a->offset)
            : (ind_base_vram + (a->offset - copy_k->inline_size));
        if (a->arg_index == 1) c->h2d_dst_vram[b] = vram_loc;
        if (a->arg_index == 2) c->h2d_nu4_vram[b] = vram_loc;
      }
    }
    c->h2d_rec[b] = b70_batch_end_record(c, 0);
    c->h2d_last_nu4[b] = nu4;
  }
  // Pre-record 1 permanent 256 KiB D2H copy_u4 batch (src_va -> SRAM_VA_0 + CQ_DOORBELL!)
  {
    uint32_t nu4 = (uint32_t)(SRAM_HALF / 16ULL);
    uint64_t args[3] = {0ULL, SRAM_VA_0, (uint64_t)nu4};
    b70_batch_begin_record(c);
    uint64_t bb_base_vram = c->rec_bb_arena.vram + ((c->rec_bb_off + 63ULL) & ~63ULL);
    uint64_t ind_base_vram = c->rec_ind_arena.vram + c->rec_ind_start;
    b70_batch_dispatch(c, &c->copy_k, (nu4 + 255u) / 256u, 1, 1, 256, 1, 1, args, 3, 0);
    uint32_t w_dw = 40;
    c->d2h_gx_vram = bb_base_vram + (uint64_t)(w_dw + 7) * 4ULL;
    for (int i = 0; i < copy_k->n_payload; ++i) {
      const B70PayloadArg *a = &copy_k->payload[i];
      if (a->arg_type == 5 || a->arg_type == 6) {
        uint64_t vram_loc = (a->offset < copy_k->inline_size)
            ? (bb_base_vram + (uint64_t)(w_dw + 32) * 4ULL + a->offset)
            : (ind_base_vram + (a->offset - copy_k->inline_size));
        if (a->arg_index == 0) c->d2h_src_vram = vram_loc;
        if (a->arg_index == 2) c->d2h_nu4_vram = vram_loc;
      }
    }
    c->d2h_rec = b70_batch_end_record(c, 1);
    c->d2h_last_nu4 = nu4;
  }
}

void b70_batch_begin(B70Ctx *c) {
  c->recording = 0;
  c->bb_len = 0;
  c->ind_len = 0;
  c->batch_walkers = 0;
  c->last_isa_va = 0;
}

void b70_batch_begin_record(B70Ctx *c) {
  c->recording = 1;
  c->rec_ind_start = (c->rec_ind_off + 63ULL) & ~63ULL;
  c->bb_len = 0;
  c->ind_len = 0;
  c->batch_walkers = 0;
  c->last_isa_va = 0;
}

int b70_batch_dispatch(B70Ctx *c, const B70Kernel *k,
                       uint32_t gx, uint32_t gy, uint32_t gz,
                       uint32_t lx, uint32_t ly, uint32_t lz,
                       const uint64_t *args, int n_args, int need_flush_after)
{
  (void)n_args;
  uint8_t ct[256];
  memset(ct, 0, k->ct_size);
  uint32_t groups[3] = {gx, gy, gz};
  uint32_t local[3]  = {lx, ly, lz};
  uint32_t gsize[3]  = {gx * lx, gy * ly, gz * lz};
  uint32_t wdim = (gsize[2] > 1) ? 3u : ((gsize[1] > 1) ? 2u : 1u);

  for (int i = 0; i < k->n_payload; ++i) {
    const B70PayloadArg *a = &k->payload[i];
    if (a->arg_type == 0)      memset(ct + a->offset, 0, a->size);
    else if (a->arg_type == 1) memcpy(ct + a->offset, local, a->size);
    else if (a->arg_type == 2) memcpy(ct + a->offset, groups, a->size);
    else if (a->arg_type == 3) memcpy(ct + a->offset, gsize, a->size);
    else if (a->arg_type == 4) memcpy(ct + a->offset, &wdim, a->size);
    else if (a->arg_type == 7) memcpy(ct + a->offset, &k->const_va, a->size);
    else {
      uint64_t v = args[a->arg_index];
      memcpy(ct + a->offset, &v, a->size);
    }
  }

  uint32_t inline_sz = k->inline_size;
  uint8_t inline_b[32];
  memset(inline_b, 0, 32);
  if (inline_sz && k->ct_size) {
    uint32_t cp = k->ct_size < inline_sz ? k->ct_size : inline_sz;
    if (cp > 32) cp = 32;
    memcpy(inline_b, ct, cp);
  }
  uint32_t items = lx * ly * lz;
  uint32_t ind_bytes = (k->ct_size > inline_sz) ? ((k->ct_size - inline_sz + 31u) & ~31u) : 0u;
  // ESIMD (simd==1) prologue loads align32(ct_size) cross-thread at ind_va+0 AND items*64B per-thread packed_local_ids at ind_va+esimd_ct_pad!
  uint32_t esimd_ct_pad = 0;
  if (k->simd == 1) {
    esimd_ct_pad = (ind_bytes + 31u) & ~31u;
    ind_bytes = esimd_ct_pad + items * 64u;
  }
  uint64_t ind_va = 0;
  if (ind_bytes) {
    uint32_t ind_off = (c->ind_len + 63u) & ~63u;
    if (ind_off + ind_bytes > IND_MAX_B) return -1;
    memset(c->ind_data + c->ind_len, 0, ind_off - c->ind_len + ind_bytes);
    memcpy(c->ind_data + ind_off, ct + inline_sz, k->ct_size - inline_sz);
    if (k->simd == 1) {
      for (uint32_t tz = 0, ti = 0; tz < lz; ++tz) {
        for (uint32_t ty = 0; ty < ly; ++ty) {
          for (uint32_t tx = 0; tx < lx; ++tx, ++ti) {
            uint16_t lid[3] = {(uint16_t)tx, (uint16_t)ty, (uint16_t)tz};
            memcpy(c->ind_data + ind_off + esimd_ct_pad + ti * 64u, lid, 6);
          }
        }
      }
    }
    uint64_t base_va = c->recording ? (c->rec_ind_arena.va + c->rec_ind_start) : c->ind_buf[c->bb_slot].va;
    ind_va = base_va + ind_off;
    c->ind_len = ind_off + ind_bytes;
  }

  const uint32_t mocs = 2u;
  const uint32_t l1   = 2u;
  if (c->batch_walkers == 0) {
    emit_pipe_control(c, 1, 0, 0);
    emit_sba(c, k->isa_va, 1, mocs, l1);
    emit_pipe_control(c, 1, 1, 0);
    emit_cfe_state(c);
    c->last_isa_va = k->isa_va;
  } else if (k->isa_va != c->last_isa_va) {
    emit_sba(c, k->isa_va, 0, mocs, l1);
    c->last_isa_va = k->isa_va;
  }

  uint32_t simd_eff = (k->simd == 1) ? 16u : k->simd;
  uint32_t nthreads = (k->simd == 1) ? items : ((items + k->simd - 1) / k->simd);
  uint32_t rem = items % simd_eff;
  uint32_t mask = (k->simd == 1) ? 0xFFFFFFFFu : ((rem == 0) ? (k->simd == 32 ? 0xFFFFFFFFu : ((1u << k->simd) - 1u)) : ((1u << rem) - 1u));
  uint32_t hw_ids = k->local_channels > 0 ? 1u : 0u;
  uint32_t simd_enc = (k->simd == 16) ? 1u : 2u; // SIMD32 (2) for SIMD32 AND ESIMD (simd==1)!

  uint32_t *dw = &c->bb_dw[c->bb_len];
  memset(dw, 0, 40 * 4);
  put_bits(dw, 0, 7, 38);
  if (k->simd == 1 && (strstr(k->name, "Dpas") != NULL || strstr(k->name, "dpas") != NULL || strstr(k->name, "gr_up") != NULL)) put_bits(dw, 14, 14, 1u); // SystolicModeEnable = 1 for Xe2 XMX DPAS!
  put_bits(dw, 18, 23, 2);
  put_bits(dw, 24, 26, 2);
  put_bits(dw, 27, 28, 2);
  put_bits(dw, 29, 31, 3);
  const int B = 32;
  put_bits(dw, B + 32, B + 48, ind_bytes);
  if (ind_bytes) put_bits(dw, B + 70, B + 95, ind_va >> 6);
  put_bits(dw, B + 113, B + 114, simd_enc);
  put_bits(dw, B + 121, B + 121, (inline_sz && k->ct_size) ? 1u : 0u);
  put_bits(dw, B + 122, B + 124, (1u << k->local_channels) - 1u);
  put_bits(dw, B + 125, B + 125, hw_ids);
  put_bits(dw, B + 126, B + 127, simd_enc);
  put_bits(dw, B + 128, B + 159, mask);
  if (hw_ids) {
    put_bits(dw, B + 160, B + 169, lx - 1);
    put_bits(dw, B + 170, B + 179, ly - 1);
    put_bits(dw, B + 180, B + 189, lz - 1);
  }
  put_bits(dw, B + 192, B + 223, gx);
  put_bits(dw, B + 224, B + 255, gy);
  put_bits(dw, B + 256, B + 287, gz);
  const int IDD = B + 576;
  if (hw_ids) put_bits(dw, IDD + 6, IDD + 31, k->skip >> 6);
  if (k->simd == 1) put_bits(dw, IDD + 82, IDD + 82, 1u); // SingleProgramFlow = 1 for ESIMD!
  put_bits(dw, IDD + 160, IDD + 169, nthreads);
  for (int j = 0; j < 8; ++j) {
    uint32_t w; memcpy(&w, inline_b + j * 4, 4);
    dw[(B + 992) / 32 + j] = w;
  }
  c->bb_len += 40;
  c->batch_walkers++;
  if (need_flush_after) emit_pipe_control(c, 1, 0, 1);
  return 0;
}

B70Recorded b70_batch_end_record(B70Ctx *c, int ring_cq_for_d2h) {
  emit_pipe_control(c, 1, 0, 1);
  if (ring_cq_for_d2h) {
    emit_mi_store_imm_ppgtt(c, CQ_DOORBELL_VA, 0u);
  }
  emit_bb_end(c);
  uint64_t bb_off = (c->rec_bb_off + 63ULL) & ~63ULL;
  uint64_t bb_bytes = (uint64_t)c->bb_len * 4ULL;
  if (bb_off + bb_bytes > c->rec_bb_arena.size || c->rec_ind_start + c->ind_len > c->rec_ind_arena.size) {
    fprintf(stderr, "b70_native: rec arena overflow!\n");
    return (B70Recorded){0, 0, 0};
  }
  if (c->ind_len) {
    b70_vwrite(c, c->rec_ind_arena.vram + c->rec_ind_start, c->ind_data, c->ind_len);
    c->rec_ind_off = c->rec_ind_start + c->ind_len;
  }
  b70_vwrite(c, c->rec_bb_arena.vram + bb_off, c->bb_dw, bb_bytes);
  c->rec_bb_off = bb_off + bb_bytes;
  c->recording = 0;
  return (B70Recorded){c->rec_bb_arena.va + bb_off, c->bb_len, c->ind_len};
}

// Core low-level CCS0 execlist submit for a batch buffer already in VRAM at `bb_va`.
// Optional: arm_d2h_sectors > 0 arms 0xF2|0x8000 bulk IN BEFORE submitting the batch!
static int submit_bb_va_internal(B70Ctx *c, uint64_t bb_va, int arm_d2h_sectors, int arm_d2h_slots) {
  c->seq++;

  if (c->ring_fifo) {
    // PERSISTENT 16 KiB CCS0 LITE-RESTORE FIFO RING:
    //   - Constant ctx_id=1 -> Intel Xe2 Hardware Lite-Restore appends directly behind active batches in FIFO order!
    //   - ZERO LRC HEAD reset, ZERO Batch B -> Batch A fence wait needed!
    //   - Only 6 pokes (bb_lo, seq, LRC TAIL, ELSP lo/hi/load) — bb_hi pre-seeded!
    uint32_t slot = (c->ring_tail >> 5) & 511u;
    uint32_t next_tail = (c->ring_tail + 32u) & 0x3FFFu;
    uint32_t bb_hi = (uint32_t)(bb_va >> 32);
    uint64_t desc = (c->ctx_ggtt + 0x4000ULL) | 1ULL | (3ULL << 3) | (1ULL << 8) | (1ULL << 39);
    u_begin(c);
    int rc = 0;
    if (arm_d2h_sectors > 0) {
      rc = u_ctrl(c, 0x40, 0xF2, (uint16_t)(arm_d2h_sectors | 0x8000), (uint16_t)(arm_d2h_slots << 8), NULL, 0);
    }
    if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 4u, (uint32_t)(bb_va & 0xFFFFFFFFULL));
    if (!rc && bb_hi != c->slot_bb_hi[slot]) {
      rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 8u, bb_hi);
      c->slot_bb_hi[slot] = bb_hi;
    }
    if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 24u, c->seq);
    if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 0x5000 + 0x07 * 4, next_tail);
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x510, (uint32_t)(desc & 0xFFFFFFFFULL));
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x514, (uint32_t)(desc >> 32));
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x550, 1u);
    c->ring_tail = next_tail;
    return u_finish(c, rc, 6000);
  }

  c->ctx_id++;
  uint64_t desc = (c->ctx_ggtt + 0x4000ULL) | 1ULL | (3ULL << 3) | (1ULL << 8) | ((uint64_t)c->ctx_id << 39);

  if (!c->fast_submit) {
    uint32_t ring[11] = {
      0x04000001u, 0x18800101u,
      (uint32_t)(bb_va & 0xFFFFFFFFULL), (uint32_t)(bb_va >> 32), 0u,
      0x10400002u, (uint32_t)c->fence_ggtt, 0u, c->seq, 0u, 0u
    };
    b70_vwrite(c, c->ctx_vram + 0x5000, c->regs_template, sizeof(c->regs_template));
    b70_vwrite(c, c->ctx_vram, ring, sizeof(ring));
    u_begin(c);
    int rc = 0;
    if (arm_d2h_sectors > 0) {
      rc = u_ctrl(c, 0x40, 0xF2, (uint16_t)(arm_d2h_sectors | 0x8000), (uint16_t)(arm_d2h_slots << 8), NULL, 0);
    }
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x510, (uint32_t)(desc & 0xFFFFFFFFULL));
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x514, (uint32_t)(desc >> 32));
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x550, 1u);
    return u_finish(c, rc, 6000);
  }

  // FAST PATH: ONE SINGLE ASYNC LIBUSB BATCH (~0.18 ms!!):
  //   - Optional 0xF2|0x8000 IN arm (must precede GPU submit!)
  //   - 3 pokes to ring (bb_lo, bb_hi, seq)
  //   - 2 pokes to LRC (HEAD=0 at +0x05*4, TAIL=44 at +0x07*4)
  //   - 3 pokes to ELSP (0x510, 0x514, 0x550)
  //   Total: 8-9 control transfers pipelined in ONE async USB round!
  u_begin(c);
  int rc = 0;
  uint32_t bb_hi = (uint32_t)(bb_va >> 32);
  if (arm_d2h_sectors > 0) {
    rc = u_ctrl(c, 0x40, 0xF2, (uint16_t)(arm_d2h_sectors | 0x8000), (uint16_t)(arm_d2h_slots << 8), NULL, 0);
  }
  if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 2 * 4, (uint32_t)(bb_va & 0xFFFFFFFFULL));
  if (!rc && bb_hi != c->last_bb_hi) {
    rc = u_poke(c, BAR2 + c->ctx_vram + 3 * 4, bb_hi);
    c->last_bb_hi = bb_hi;
  }
  if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 8 * 4, c->seq);
  if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 0x5000 + 0x05 * 4, 0u);
  if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 0x5000 + 0x07 * 4, 11u * 4u);
  if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x510, (uint32_t)(desc & 0xFFFFFFFFULL));
  if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x514, (uint32_t)(desc >> 32));
  if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x550, 1u);
  return u_finish(c, rc, 6000);
}

int b70_submit_recorded_async(B70Ctx *c, const B70Recorded *rec) {
  return submit_bb_va_internal(c, rec->bb_va, 0, 0);
}

double b70_submit_recorded(B70Ctx *c, const B70Recorded *rec, double timeout_s) {
  if (submit_bb_va_internal(c, rec->bb_va, 0, 0) != 0) return -1.0;
  return b70_batch_wait(c, timeout_s);
}

double b70_submit_recorded_and_d2h(B70Ctx *c, const B70Recorded *rec, void *d2h_dst, size_t d2h_bytes, double timeout_s) {
  size_t wire = (d2h_bytes + 511ULL) & ~511ULL;
  if (wire == 0) wire = 512;
  int nsec = (int)(wire / 512ULL);
  int nslots = (int)((wire + SRAM_SLOT_SZ - 1ULL) / SRAM_SLOT_SZ);
  double t0 = now_sec();
  if (submit_bb_va_internal(c, rec->bb_va, nsec, nslots) != 0) return -1.0;
  // Bulk IN blocks until B70 writes payload to SRAM_VA_0 and rings CQ_DOORBELL_VA!
  u_begin(c);
  int rc = u_bulk(c, 0x81, c->bulk_stage, (int)wire, (unsigned)(timeout_s * 1000.0));
  if (u_finish(c, rc, timeout_s * 1000.0) != 0) {
    fprintf(stderr, "b70_native: d2h bulk IN failed! HEAD=%#x TAIL=%#x IPEHR=%#x\n",
            mmio_rd(c, CCS0 + 0x34), mmio_rd(c, CCS0 + 0x30), mmio_rd(c, CCS0 + 0x68));
    return -2.0;
  }
  memcpy(d2h_dst, c->bulk_stage, d2h_bytes);
  // CQ_DOORBELL is emitted AFTER PIPE_CONTROL(cs_stall+flush) at the very end of the batch;
  // by the time USB bulk IN completes (~50us), CCS0's 4-dword ring fence+ctx save (<3us) is already complete.
  if (!c->skip_d2h_fence) {
    if (b70_batch_wait(c, timeout_s) < 0) return -3.0;
  }
  return (now_sec() - t0) * 1000.0;
}

static int h2d_fast_impl(B70Ctx *c, uint64_t dst_va, const void *host_src, size_t len, int wait_end);
static int wait_fence_seq(B70Ctx *c, uint32_t want, double timeout_s);

int b70_batch_submit_async(B70Ctx *c) {
  emit_pipe_control(c, 1, 0, 1);
  emit_bb_end(c);
  int sl = c->bb_slot;
  if (c->bb_slot_seq[sl] != 0) {
    if (wait_fence_seq(c, c->bb_slot_seq[sl], 15.0) < 0) return -1;
    c->bb_slot_seq[sl] = 0;
  }
  B70Buf ind = c->ind_buf[sl];
  uint32_t bb_off = (c->ind_len + 63u) & ~63u;
  uint32_t bb_bytes = c->bb_len * 4u;
  uint32_t tot_bytes = bb_off + bb_bytes;
  static uint32_t max_stage_seen = 0;
  if (tot_bytes > max_stage_seen) {
    max_stage_seen = tot_bytes;
    if (tot_bytes > SRAM_FULL || getenv("B70_STAGE_DEBUG")) {
      fprintf(stderr, "b70_native: stage_async peak tot_bytes=%u (ind=%u bb=%u, SRAM_FULL=%llu)%s\n",
              tot_bytes, c->ind_len, bb_bytes, (unsigned long long)SRAM_FULL,
              tot_bytes > SRAM_FULL ? " [OVERFLOW!]" : "");
    }
  }
  uint64_t bb_va = ind.va + bb_off;
  if (c->has_copy_k && c->ring_fifo && tot_bytes > 512u && tot_bytes <= SRAM_HALF) {
    if (bb_off > c->ind_len) memset(c->ind_data + c->ind_len, 0, bb_off - c->ind_len);
    memcpy(c->ind_data + bb_off, c->bb_dw, bb_bytes);
    if (h2d_fast_impl(c, ind.va, c->ind_data, tot_bytes, 0) != 0) return -1;
  } else {
    if (c->ind_len) b70_vwrite(c, ind.vram, c->ind_data, c->ind_len);
    b70_vwrite(c, ind.vram + bb_off, c->bb_dw, bb_bytes);
  }
  int rc = submit_bb_va_internal(c, bb_va, 0, 0);
  c->bb_slot_seq[sl] = c->seq;
  c->bb_slot ^= 1;
  return rc;
}

double b70_batch_submit_and_d2h(B70Ctx *c, void *d2h_dst, size_t d2h_bytes, double timeout_s) {
  emit_pipe_control(c, 1, 0, 1);
  emit_mi_store_imm_ppgtt(c, CQ_DOORBELL_VA, 0u);
  emit_bb_end(c);
  int sl = c->bb_slot;
  if (c->bb_slot_seq[sl] != 0) {
    if (wait_fence_seq(c, c->bb_slot_seq[sl], 15.0) < 0) return -1.0;
    c->bb_slot_seq[sl] = 0;
  }
  B70Buf ind = c->ind_buf[sl];
  uint32_t bb_off = (c->ind_len + 63u) & ~63u;
  uint32_t bb_bytes = c->bb_len * 4u;
  uint32_t tot_bytes = bb_off + bb_bytes;
  static uint32_t max_stage_seen = 0;
  if (tot_bytes > max_stage_seen) {
    max_stage_seen = tot_bytes;
    if (tot_bytes > SRAM_FULL || getenv("B70_STAGE_DEBUG")) {
      fprintf(stderr, "b70_native: stage_async peak tot_bytes=%u (ind=%u bb=%u, SRAM_FULL=%llu)%s\n",
              tot_bytes, c->ind_len, bb_bytes, (unsigned long long)SRAM_FULL,
              tot_bytes > SRAM_FULL ? " [OVERFLOW!]" : "");
    }
  }
  uint64_t bb_va = ind.va + bb_off;
  if (c->has_copy_k && c->ring_fifo && tot_bytes > 512u && tot_bytes <= SRAM_HALF) {
    if (bb_off > c->ind_len) memset(c->ind_data + c->ind_len, 0, bb_off - c->ind_len);
    memcpy(c->ind_data + bb_off, c->bb_dw, bb_bytes);
    if (h2d_fast_impl(c, ind.va, c->ind_data, tot_bytes, 0) != 0) return -1.0;
  } else {
    if (c->ind_len) b70_vwrite(c, ind.vram, c->ind_data, c->ind_len);
    b70_vwrite(c, ind.vram + bb_off, c->bb_dw, bb_bytes);
  }
  c->bb_slot ^= 1;
  B70Recorded tmp = {bb_va, c->bb_len, c->ind_len};
  double ms = b70_submit_recorded_and_d2h(c, &tmp, d2h_dst, d2h_bytes, timeout_s);
  c->bb_slot_seq[sl] = c->seq;
  return ms;
}

double b70_batch_wait(B70Ctx *c, double timeout_s) {
  double t0 = now_sec();
  while (vram_rd32(c, c->fence_vram) != c->seq) {
    if (now_sec() - t0 > timeout_s) {
      fprintf(stderr, "b70_native: submit timeout! HEAD=%#x TAIL=%#x IPEHR=%#x EIR=%#x\n",
              mmio_rd(c, CCS0 + 0x34), mmio_rd(c, CCS0 + 0x30),
              mmio_rd(c, CCS0 + 0x68), mmio_rd(c, CCS0 + 0xB0));
      return -1.0;
    }
  }
  c->h2d_bank_seq[0] = 0; c->h2d_bank_seq[1] = 0;
  c->bb_slot_seq[0] = 0;  c->bb_slot_seq[1] = 0;
  return (now_sec() - t0) * 1000.0;
}

double b70_batch_submit(B70Ctx *c, double timeout_s) {
  if (b70_batch_submit_async(c) != 0) return -1.0;
  return b70_batch_wait(c, timeout_s);
}

uint64_t b70_batch_reserve_ind(B70Ctx *c, const void *src, size_t len) {
  if (!src || len == 0) return 0ULL;
  uint32_t off = (c->ind_len + 63u) & ~63u;
  if (off + len > IND_MAX_B) return 0ULL;
  if (off > c->ind_len) memset(c->ind_data + c->ind_len, 0, off - c->ind_len);
  memcpy(c->ind_data + off, src, len);
  c->ind_len = off + (uint32_t)len;
  uint64_t base_va = c->recording ? (c->rec_ind_arena.va + c->rec_ind_start) : c->ind_buf[c->bb_slot].va;
  return base_va + off;
}

uint64_t b70_batch_stage_async(B70Ctx *c, int *slot_out) {
  emit_pipe_control(c, 1, 0, 1);
  emit_bb_end(c);
  int sl = c->bb_slot;
  if (c->bb_slot_seq[sl] != 0) {
    if (wait_fence_seq(c, c->bb_slot_seq[sl], 15.0) < 0) return 0ULL;
    c->bb_slot_seq[sl] = 0;
  }
  B70Buf ind = c->ind_buf[sl];
  uint32_t bb_off = (c->ind_len + 63u) & ~63u;
  uint32_t bb_bytes = c->bb_len * 4u;
  uint32_t tot_bytes = bb_off + bb_bytes;
  static uint32_t max_stage_seen = 0;
  if (tot_bytes > max_stage_seen) {
    max_stage_seen = tot_bytes;
    if (tot_bytes > SRAM_FULL || getenv("B70_STAGE_DEBUG")) {
      fprintf(stderr, "b70_native: stage_async peak tot_bytes=%u (ind=%u bb=%u, SRAM_FULL=%llu)%s\n",
              tot_bytes, c->ind_len, bb_bytes, (unsigned long long)SRAM_FULL,
              tot_bytes > SRAM_FULL ? " [OVERFLOW!]" : "");
    }
  }
  uint64_t bb_va = ind.va + bb_off;
  if (c->has_copy_k && c->ring_fifo && tot_bytes > 512u) {
    if (bb_off > c->ind_len) memset(c->ind_data + c->ind_len, 0, bb_off - c->ind_len);
    memcpy(c->ind_data + bb_off, c->bb_dw, bb_bytes);
    if (h2d_fast_impl(c, ind.va, c->ind_data, tot_bytes, 0) != 0) return 0ULL;
  } else {
    if (c->ind_len) b70_vwrite(c, ind.vram, c->ind_data, c->ind_len);
    b70_vwrite(c, ind.vram + bb_off, c->bb_dw, bb_bytes);
  }
  c->bb_slot ^= 1;
  if (slot_out) *slot_out = sl;
  return bb_va;
}

int b70_submit_bb_va_async(B70Ctx *c, uint64_t bb_va, int slot) {
  int rc = submit_bb_va_internal(c, bb_va, 0, 0);
  if (rc == 0 && (slot == 0 || slot == 1)) c->bb_slot_seq[slot] = c->seq;
  return rc;
}

// ============================================================================
// Fast Pipelined 2x256 KiB SRAM H2D DMA (MI_SEMAPHORE_WAIT + async 0xF2 bulk OUT!)
// ============================================================================
static int wait_h2d_sem(B70Ctx *c, uint32_t want, double timeout_s) {
  double t0 = now_sec();
  for (;;) {
    uint32_t cur = vram_rd32(c, c->h2d_sem_vram);
    if (((cur - want) & 0xFFFFFFFFu) < 0x80000000u) return 0;
    if (now_sec() - t0 > timeout_s) {
      fprintf(stderr, "b70_native: h2d_sem timeout want=%u cur=%u HEAD=%#x TAIL=%#x IPEHR=%#x\n",
              want, cur, mmio_rd(c, CCS0 + 0x34), mmio_rd(c, CCS0 + 0x30), mmio_rd(c, CCS0 + 0x68));
      return -1;
    }
  }
}

static int queue_h2d_submit_pokes(B70Ctx *c, int bank, uint64_t dva, uint32_t nu4) {
  c->seq++;
  uint64_t bb_va = c->h2d_rec[bank].bb_va;
  uint32_t bb_hi = (uint32_t)(bb_va >> 32);
  int rc = u_poke(c, BAR2 + c->h2d_dst_vram[bank], (uint32_t)(dva & 0xFFFFFFFFULL));
  if (!rc) rc = u_poke(c, BAR2 + c->h2d_dst_vram[bank] + 4, (uint32_t)(dva >> 32));
  if (!rc && nu4 != c->h2d_last_nu4[bank]) {
    rc = u_poke(c, BAR2 + c->h2d_nu4_vram[bank], nu4);
    if (!rc) rc = u_poke(c, BAR2 + c->h2d_gx_vram[bank], (nu4 + 255u) / 256u);
    c->h2d_last_nu4[bank] = nu4;
  }
  if (c->ring_fifo) {
    uint32_t slot = (c->ring_tail >> 5) & 511u;
    uint32_t next_tail = (c->ring_tail + 32u) & 0x3FFFu;
    uint64_t desc = (c->ctx_ggtt + 0x4000ULL) | 1ULL | (3ULL << 3) | (1ULL << 8) | (1ULL << 39);
    if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 4u, (uint32_t)(bb_va & 0xFFFFFFFFULL));
    if (!rc && bb_hi != c->slot_bb_hi[slot]) {
      rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 8u, bb_hi);
      c->slot_bb_hi[slot] = bb_hi;
    }
    if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 24u, c->seq);
    if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 0x5000 + 0x07 * 4, next_tail);
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x510, (uint32_t)(desc & 0xFFFFFFFFULL));
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x514, (uint32_t)(desc >> 32));
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x550, 1u);
    c->ring_tail = next_tail;
  } else {
    c->ctx_id++;
    uint64_t desc = (c->ctx_ggtt + 0x4000ULL) | 1ULL | (3ULL << 3) | (1ULL << 8) | ((uint64_t)c->ctx_id << 39);
    if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 2 * 4, (uint32_t)(bb_va & 0xFFFFFFFFULL));
    if (!rc && bb_hi != c->last_bb_hi) {
      rc = u_poke(c, BAR2 + c->ctx_vram + 3 * 4, bb_hi);
      c->last_bb_hi = bb_hi;
    }
    if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 8 * 4, c->seq);
    if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 0x5000 + 0x05 * 4, 0u);
    if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 0x5000 + 0x07 * 4, 11u * 4u);
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x510, (uint32_t)(desc & 0xFFFFFFFFULL));
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x514, (uint32_t)(desc >> 32));
    if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x550, 1u);
  }
  return rc;
}

static int wait_fence_seq(B70Ctx *c, uint32_t want, double timeout_s) {
  double t0 = now_sec();
  for (;;) {
    uint32_t cur = vram_rd32(c, c->fence_vram);
    if (((cur - want) & 0xFFFFFFFFu) < 0x80000000u) return 0;
    if (now_sec() - t0 > timeout_s) {
      fprintf(stderr, "b70_native: fence_seq timeout want=%u cur=%u HEAD=%#x TAIL=%#x IPEHR=%#x\n",
              want, cur, mmio_rd(c, CCS0 + 0x34), mmio_rd(c, CCS0 + 0x30), mmio_rd(c, CCS0 + 0x68));
      return -1;
    }
  }
}

static int h2d_fast_impl(B70Ctx *c, uint64_t dst_va, const void *host_src, size_t len, int wait_end) {
  if (!c->has_copy_k || len == 0) return len == 0 ? 0 : -1;
  const uint8_t *src = (const uint8_t *)host_src;
  size_t pos = 0;
  int inflight = 0;

  while (pos < len) {
    int bank = c->h2d_bank;
    size_t sz = (len - pos < SRAM_HALF) ? (len - pos) : SRAM_HALF;
    size_t pad16 = (sz + 15ULL) & ~15ULL;
    size_t wire = (pad16 + 511ULL) & ~511ULL;
    if (wire == 0) wire = 512;
    int slot_start = bank * 16;
    uint16_t nsec = (uint16_t)(wire / 512ULL);
    uint16_t nslots = (uint16_t)((wire + SRAM_SLOT_SZ - 1ULL) / SRAM_SLOT_SZ);
    uint16_t idx = (uint16_t)((slot_start & 0xFF) | (nslots << 8));
    uint8_t *wsrc = (uint8_t *)(src + pos);
    if (wire != sz) {
      memcpy(c->bulk_stage, src + pos, sz);
      memset(c->bulk_stage + sz, 0, wire - sz);
      wsrc = c->bulk_stage;
    }

    // Wait for THIS bank's previous GPU copy BEFORE overwriting SRAM bank or h2d_rec[bank]'s VRAM args!
    if (c->h2d_bank_seq[bank] != 0) {
      double tw0 = now_sec();
      if (wait_fence_seq(c, c->h2d_bank_seq[bank], 15.0) < 0) return -3;
      double dw = (now_sec() - tw0) * 1e3;
      static int wlog = 0;
      if (getenv("B70_STAGE_DEBUG") && dw > 0.5 && wlog < 8) {
        fprintf(stderr, "b70_native: h2d_fast_impl waited %.2f ms on bank=%d (len=%zu pos=%zu)\n", dw, bank, len, pos);
        wlog++;
      }
      c->h2d_bank_seq[bank] = 0;
    }
    if (!c->ring_fifo && inflight) {
      if (b70_batch_wait(c, 5.0) < 0) return -3;
      inflight = 0;
    }

    u_begin(c);
    int rc = u_ctrl(c, 0x40, 0xF2, nsec, idx, NULL, 0);
    if (!rc && (c->u_fence & 2)) rc = u_drain(c, 6000);
    if (!rc) rc = u_bulk(c, 0x02, wsrc, (int)wire, 5000);
    if (u_finish(c, rc, 6000) != 0) return -2;

    u_begin(c);
    rc = queue_h2d_submit_pokes(c, bank, dst_va + pos, (uint32_t)(pad16 / 16ULL));
    if (u_finish(c, rc, 6000) != 0) return -4;

    c->h2d_bank_seq[bank] = c->seq;
    c->h2d_bank = bank ^ 1;
    inflight = 1;
    pos += sz;
  }
  if (inflight && (wait_end || !c->ring_fifo)) {
    if (b70_batch_wait(c, 5.0) < 0) return -5;
  }
  return 0;
}

int b70_h2d_fast(B70Ctx *c, uint64_t dst_va, const void *host_src, size_t len) {
  return h2d_fast_impl(c, dst_va, host_src, len, 1);
}

int b70_h2d_fast_nowait(B70Ctx *c, uint64_t dst_va, const void *host_src, size_t len) {
  return h2d_fast_impl(c, dst_va, host_src, len, 0);
}

// ============================================================================
// Fast CQ-Triggered 256 KiB Chunked SRAM D2H DMA (~340 MB/s!)
// ============================================================================
int b70_d2h_fast(B70Ctx *c, uint64_t src_va, void *host_dst, size_t len) {
  if (!c->has_copy_k || len == 0) return len == 0 ? 0 : -1;
  // Note: d2h_rec runs on the same CCS0 FIFO after any queued h2d_rec[0] copy, so SRAM_VA_0 is
  // guaranteed free on the GPU side, and clearing h2d_bank_seq[0] after D2H keeps state clean.
  uint8_t *dst = (uint8_t *)host_dst;
  size_t pos = 0;
  uint64_t bb_va = c->d2h_rec.bb_va;
  uint32_t bb_hi = (uint32_t)(bb_va >> 32);

  static int use_d2h_512k = -1;
  if (use_d2h_512k < 0) {
    const char *e = getenv("B70_D2H_512K");
    use_d2h_512k = (e && e[0] == '0') ? 0 : 1;
  }
  const size_t max_chunk = use_d2h_512k ? SRAM_FULL : SRAM_HALF;

  while (pos < len) {
    size_t sz = (len - pos < max_chunk) ? (len - pos) : max_chunk;
    size_t pad16 = (sz + 15ULL) & ~15ULL;
    size_t wire = (pad16 + 511ULL) & ~511ULL;
    if (wire == 0) wire = 512;
    uint32_t nu4 = (uint32_t)(pad16 / 16ULL);
    uint16_t nsec = (uint16_t)(wire / 512ULL);
    uint16_t nslots = (uint16_t)((wire + SRAM_SLOT_SZ - 1ULL) / SRAM_SLOT_SZ);
    uint64_t sva = src_va + pos;
    c->seq++;

    u_begin(c);
    int rc = u_ctrl(c, 0x40, 0xF2, (uint16_t)(nsec | 0x8000), (uint16_t)(nslots << 8), NULL, 0);
    if (!rc) rc = u_poke(c, BAR2 + c->d2h_src_vram, (uint32_t)(sva & 0xFFFFFFFFULL));
    if (!rc) rc = u_poke(c, BAR2 + c->d2h_src_vram + 4, (uint32_t)(sva >> 32));
    if (!rc && nu4 != c->d2h_last_nu4) {
      rc = u_poke(c, BAR2 + c->d2h_nu4_vram, nu4);
      if (!rc) rc = u_poke(c, BAR2 + c->d2h_gx_vram, (nu4 + 255u) / 256u);
      c->d2h_last_nu4 = nu4;
    }
    if (c->ring_fifo) {
      uint32_t slot = (c->ring_tail >> 5) & 511u;
      uint32_t next_tail = (c->ring_tail + 32u) & 0x3FFFu;
      uint64_t desc = (c->ctx_ggtt + 0x4000ULL) | 1ULL | (3ULL << 3) | (1ULL << 8) | (1ULL << 39);
      if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 4u, (uint32_t)(bb_va & 0xFFFFFFFFULL));
      if (!rc && bb_hi != c->slot_bb_hi[slot]) {
        rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 8u, bb_hi);
        c->slot_bb_hi[slot] = bb_hi;
      }
      if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + slot * 32u + 24u, c->seq);
      if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 0x5000 + 0x07 * 4, next_tail);
      if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x510, (uint32_t)(desc & 0xFFFFFFFFULL));
      if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x514, (uint32_t)(desc >> 32));
      if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x550, 1u);
      c->ring_tail = next_tail;
    } else {
      c->ctx_id++;
      uint64_t desc = (c->ctx_ggtt + 0x4000ULL) | 1ULL | (3ULL << 3) | (1ULL << 8) | ((uint64_t)c->ctx_id << 39);
      if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 2 * 4, (uint32_t)(bb_va & 0xFFFFFFFFULL));
      if (!rc && bb_hi != c->last_bb_hi) {
        rc = u_poke(c, BAR2 + c->ctx_vram + 3 * 4, bb_hi);
        c->last_bb_hi = bb_hi;
      }
      if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 8 * 4, c->seq);
      if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 0x5000 + 0x05 * 4, 0u);
      if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 0x5000 + 0x07 * 4, 11u * 4u);
      if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x510, (uint32_t)(desc & 0xFFFFFFFFULL));
      if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x514, (uint32_t)(desc >> 32));
      if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x550, 1u);
    }
    if (u_finish(c, rc, 6000) != 0) return -2;

    uint8_t *rdst = (wire == sz) ? (dst + pos) : c->bulk_stage;
    u_begin(c);
    rc = u_bulk(c, 0x81, rdst, (int)wire, 15000);
    if (u_finish(c, rc, 15000) != 0) {
      fprintf(stderr, "b70_native: d2h_fast bulk IN failed at pos=%zu! HEAD=%#x TAIL=%#x IPEHR=%#x\n",
              pos, mmio_rd(c, CCS0 + 0x34), mmio_rd(c, CCS0 + 0x30), mmio_rd(c, CCS0 + 0x68));
      return -3;
    }
    if (rdst != dst + pos) memcpy(dst + pos, c->bulk_stage, sz);
    pos += sz;
  }
  if (!c->skip_d2h_fence) {
    if (b70_batch_wait(c, 5.0) < 0) return -4;
  } else {
    c->h2d_bank_seq[0] = 0; c->h2d_bank_seq[1] = 0;
    c->bb_slot_seq[0] = 0;  c->bb_slot_seq[1] = 0;
  }
  return 0;
}

int b70_d2h_fast_and_submit_bb(B70Ctx *c, uint64_t src_va, void *host_dst, size_t len, uint64_t next_bb_va, int next_slot) {
  if (!c->has_copy_k || len == 0) return len == 0 ? 0 : -1;
  if (!c->ring_fifo || len > SRAM_FULL || next_bb_va == 0ULL) {
    int rc = b70_d2h_fast(c, src_va, host_dst, len);
    if (rc != 0) return rc;
    if (next_bb_va != 0ULL) return b70_submit_bb_va_async(c, next_bb_va, next_slot);
    return 0;
  }
  size_t pad16 = (len + 15ULL) & ~15ULL;
  size_t wire = (pad16 + 511ULL) & ~511ULL;
  if (wire == 0) wire = 512;
  uint32_t nu4 = (uint32_t)(pad16 / 16ULL);
  uint16_t nsec = (uint16_t)(wire / 512ULL);
  uint16_t nslots = (uint16_t)((wire + SRAM_SLOT_SZ - 1ULL) / SRAM_SLOT_SZ);
  uint64_t d2h_bb_va = c->d2h_rec.bb_va;
  uint32_t d2h_bb_hi = (uint32_t)(d2h_bb_va >> 32);
  uint32_t nxt_bb_hi = (uint32_t)(next_bb_va >> 32);

  uint32_t seq_d2h = ++c->seq;
  uint32_t seq_nxt = ++c->seq;
  uint32_t slot0 = (c->ring_tail >> 5) & 511u;
  uint32_t tail1 = (c->ring_tail + 32u) & 0x3FFFu;
  uint32_t slot1 = (tail1 >> 5) & 511u;
  uint32_t tail2 = (tail1 + 32u) & 0x3FFFu;
  uint64_t desc = (c->ctx_ggtt + 0x4000ULL) | 1ULL | (3ULL << 3) | (1ULL << 8) | (1ULL << 39);

  u_begin(c);
  int rc = u_ctrl(c, 0x40, 0xF2, (uint16_t)(nsec | 0x8000), (uint16_t)(nslots << 8), NULL, 0);
  if (!rc) rc = u_poke(c, BAR2 + c->d2h_src_vram, (uint32_t)(src_va & 0xFFFFFFFFULL));
  if (!rc) rc = u_poke(c, BAR2 + c->d2h_src_vram + 4, (uint32_t)(src_va >> 32));
  if (!rc && nu4 != c->d2h_last_nu4) {
    rc = u_poke(c, BAR2 + c->d2h_nu4_vram, nu4);
    if (!rc) rc = u_poke(c, BAR2 + c->d2h_gx_vram, (nu4 + 255u) / 256u);
    c->d2h_last_nu4 = nu4;
  }
  // Ring slot 0: d2h_rec(cur) -> writes SRAM_VA_0..len and rings CQ_DOORBELL!
  if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + slot0 * 32u + 4u, (uint32_t)(d2h_bb_va & 0xFFFFFFFFULL));
  if (!rc && d2h_bb_hi != c->slot_bb_hi[slot0]) {
    rc = u_poke(c, BAR2 + c->ctx_vram + slot0 * 32u + 8u, d2h_bb_hi);
    c->slot_bb_hi[slot0] = d2h_bb_hi;
  }
  if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + slot0 * 32u + 24u, seq_d2h);
  // Ring slot 1: compute(next) -> runs on B70 IN PARALLEL WITH USB Bulk IN (0x81)!
  if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + slot1 * 32u + 4u, (uint32_t)(next_bb_va & 0xFFFFFFFFULL));
  if (!rc && nxt_bb_hi != c->slot_bb_hi[slot1]) {
    rc = u_poke(c, BAR2 + c->ctx_vram + slot1 * 32u + 8u, nxt_bb_hi);
    c->slot_bb_hi[slot1] = nxt_bb_hi;
  }
  if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + slot1 * 32u + 24u, seq_nxt);
  if (!rc) rc = u_poke(c, BAR2 + c->ctx_vram + 0x5000 + 0x07 * 4, tail2);
  if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x510, (uint32_t)(desc & 0xFFFFFFFFULL));
  if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x514, (uint32_t)(desc >> 32));
  if (!rc) rc = u_poke(c, BAR0 + CCS0 + 0x550, 1u);
  c->ring_tail = tail2;
  if (u_finish(c, rc, 6000) != 0) return -2;

  uint8_t *rdst = (wire == len) ? (uint8_t *)host_dst : c->bulk_stage;
  u_begin(c);
  rc = u_bulk(c, 0x81, rdst, (int)wire, 15000);
  if (u_finish(c, rc, 15000) != 0) {
    fprintf(stderr, "b70_native: d2h_and_submit bulk IN failed! HEAD=%#x TAIL=%#x IPEHR=%#x\n",
            mmio_rd(c, CCS0 + 0x34), mmio_rd(c, CCS0 + 0x30), mmio_rd(c, CCS0 + 0x68));
    return -3;
  }
  if (rdst != (uint8_t *)host_dst) memcpy(host_dst, c->bulk_stage, len);
  c->h2d_bank_seq[0] = 0; c->h2d_bank_seq[1] = 0;
  if (next_slot == 0 || next_slot == 1) {
    c->bb_slot_seq[next_slot ^ 1] = 0;
    c->bb_slot_seq[next_slot]     = seq_nxt;
  }
  return 0;
}

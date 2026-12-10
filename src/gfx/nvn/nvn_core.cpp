// NVN core objects on Vulkan: queue, memory pool, buffer, texture, window, sync, command buffer.
// Every NVN object/builder is memory the game owns (on its stack or heap); the shim keeps its own
// state on the host, keyed by that guest address, and never writes into the game's objects.
// Argument order and meaning come from the game's call sites (docs/engine_map.md §3).
//
// GPU virtual addresses: each memory pool gets a range in a synthetic address space (kGpuVaBase..);
// an NVN address resolves to (pool, offset) and then to that pool's VkBuffer + offset.
// CPU-visible pools import the guest's own pages (VK_EXT_external_memory_host): the game's CPU writes are
// what the GPU reads, with no copies. Textures get their own device-local VkImage (the game uploads them
// with copy commands; their bytes in the pool are not used).
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <iterator>
#include <list>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gfx/nvn/block_linear.h"
#include "gfx/nvn/frame_ring.h"
#include "gfx/nvn/nvn_internal.h"
#include "gfx/nvn/nvn_shim.h"
#include "gfx/nvn/res_scale.h"
#include "gfx/shader/maxwell_decode.h"
#include "gfx/shader/maxwell_to_spirv.h"
#include "gfx/vk/present.h"
#include "runtime/host_settings.h"

namespace armsvr {
namespace {

using vk::context;

void nop(GuestContext&, GuestMemory&) {}
void ret_true(GuestContext& c, GuestMemory&) { c.x[0] = 1; }

[[noreturn]] void fail(const GuestContext& c, const std::string& what) { throw GuestStop{"nvn: " + what, c.x[30]}; }

// ---- device settings -----------------------------------------------------------------------------------
std::uint32_t g_window_origin_mode = 0, g_depth_mode = 0;  // window_origin: 0 = LOWER_LEFT (NVN default), 1 = UPPER_LEFT
std::atomic<bool> g_vr_hud_capture_enabled{false};
std::atomic<int> g_vr_hud_capture_eye{0};
std::atomic<bool> g_vr_stereo_ubo_snapshot{false};
thread_local std::uint8_t g_vr_layer_record_kind = 0;  // 0 = none, 1 = 3D GfxLayer, 2 = 2D UI Layer
void on_window_origin_changed();
void on_depth_mode_changed();
void set_window_origin_mode(GuestContext& c, GuestMemory&) {
    const std::uint32_t v = static_cast<std::uint32_t>(c.x[1]);
    if (g_window_origin_mode != v) {
        g_window_origin_mode = v;
        on_window_origin_changed();
    }
}
void set_depth_mode(GuestContext& c, GuestMemory&) {
    const std::uint32_t v = static_cast<std::uint32_t>(c.x[1]);
    if (g_depth_mode != v) {
        g_depth_mode = v;
        on_depth_mode_changed();
    }
}
void get_window_origin_mode(GuestContext& c, GuestMemory&) { c.x[0] = g_window_origin_mode; }
void get_depth_mode(GuestContext& c, GuestMemory&) { c.x[0] = g_depth_mode; }
void timestamp_ns(GuestContext& c, GuestMemory&) {
    c.x[0] = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                            std::chrono::steady_clock::now().time_since_epoch()).count());
}

// ---- queue ---------------------------------------------------------------------------------------------
// The game sizes the queue's private memory with GetQueueMemorySize and hands it over; the shim does not use it.
constexpr std::uint64_t kQueueMemorySize = 0x10000;
void queue_memory_size(GuestContext& c, GuestMemory&) { c.x[0] = kQueueMemorySize; }

// ---- memory pools ----------------------------------------------------------------------------------------
constexpr std::uint64_t kGpuVaBase = 0x5'0000'0000, kGpuVaAlign = 0x1'0000;
struct PoolBuilder { GuestAddr storage = 0; std::uint64_t size = 0; std::uint32_t flags = 0; };
struct Pool {
    GuestAddr storage = 0;
    std::uint64_t size = 0, gpu_va = 0;
    std::uint32_t flags = 0;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceAddress vk_bda = 0;
    bool imported = false;  // backed by the guest pages
    bool virt = false;      // NVN_MEMORY_POOL_FLAGS_VIRTUAL: no storage, ranges are mapped from physical pools
    struct Mapping { GuestAddr physical; std::uint64_t phys_off, virt_off, size; };
    std::vector<Mapping> maps;  // later mappings override earlier ones
};
constexpr std::uint32_t kPoolVirtual = 0x200;
std::unordered_map<GuestAddr, PoolBuilder> g_pool_builders;
std::unordered_map<GuestAddr, Pool> g_pools;
struct PoolRange {
    std::uint64_t start_va = 0, end_va = 0;
    Pool* pool = nullptr;
};
std::vector<PoolRange> g_pool_ranges;  // sorted by start_va for cache-friendly binary search
Pool* g_pool_mru[4] = {};              // 4-entry MRU cache (UBO/VBO/IBO/C1 pools rotate every draw)
std::uint64_t g_next_va = kGpuVaBase;
void on_pool_table_changed();

Pool* find_pool_range(std::uint64_t va, std::uint64_t& offset) {
    for (int i = 0; i < 4; ++i) {
        Pool* p = g_pool_mru[i];
        if (p && va >= p->gpu_va && (va - p->gpu_va) < p->size) {
            offset = va - p->gpu_va;
            if (i != 0) {
                for (int j = i; j > 0; --j) g_pool_mru[j] = g_pool_mru[j - 1];
                g_pool_mru[0] = p;
            }
            return p;
        }
    }
    auto it = std::upper_bound(g_pool_ranges.begin(), g_pool_ranges.end(), va,
                               [](std::uint64_t v, const PoolRange& r) { return v < r.start_va; });
    if (it == g_pool_ranges.begin()) return nullptr;
    --it;
    if (va >= it->end_va) return nullptr;
    Pool* p = it->pool;
    offset = va - p->gpu_va;
    if (!p->virt) {
        g_pool_mru[3] = g_pool_mru[2];
        g_pool_mru[2] = g_pool_mru[1];
        g_pool_mru[1] = g_pool_mru[0];
        g_pool_mru[0] = p;
    }
    return p;
}

void pool_builder_defaults(GuestContext& c, GuestMemory&) { g_pool_builders[c.x[0]] = {}; }
void pool_builder_storage(GuestContext& c, GuestMemory&) {  // (builder, void* memory, size_t size)
    auto& b = g_pool_builders[c.x[0]];
    b.storage = c.x[1], b.size = c.x[2];
}
void pool_builder_flags(GuestContext& c, GuestMemory&) { g_pool_builders[c.x[0]].flags = static_cast<std::uint32_t>(c.x[1]); }

bool create_pool_memory(GuestMemory& m, Pool& p) {
    auto& vc = context();
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = p.size;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
               VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    const bool aligned = vc.host_import && vc.host_import_alignment &&
                         reinterpret_cast<std::uintptr_t>(m.host(p.storage)) % vc.host_import_alignment == 0 &&
                         p.size % vc.host_import_alignment == 0;
    if (aligned) bi.pNext = &ext;
    if (vkCreateBuffer(vc.device, &bi, nullptr, &p.buffer) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(vc.device, p.buffer, &req);

        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        if (aligned) {  // zero-copy: the guest pages become GPU memory
        VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        vkGetMemoryHostPointerPropertiesEXT(vc.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                            m.host(p.storage), &hp);
        const std::uint32_t type = vc.memory_type(req.memoryTypeBits & hp.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        if (type != UINT32_MAX) {
            VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
            imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            imp.pHostPointer = m.host(p.storage);
            flags.pNext = &imp;
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.pNext = &flags;
            ai.allocationSize = p.size;
            ai.memoryTypeIndex = type;
            if (vkAllocateMemory(vc.device, &ai, nullptr, &p.memory) == VK_SUCCESS) p.imported = true;
        }
    }
    if (!p.imported) {
        static std::atomic<int> logged_non_imported{0};
        if (logged_non_imported.fetch_add(1, std::memory_order_relaxed) < 8)
            log("nvn: pool storage 0x%llx size 0x%llx not host-imported (aligned=%d)",
                static_cast<unsigned long long>(p.storage), static_cast<unsigned long long>(p.size), aligned ? 1 : 0);
        // shortcut: not importable (unaligned or no extension): device-local memory, CPU writes are not mirrored yet.
        // Add an upload on submit for such pools when a CPU-written one shows up here.
        if (aligned) {  // the buffer was created for import; recreate a plain one
            vkDestroyBuffer(vc.device, p.buffer, nullptr);
            bi.pNext = nullptr;
            if (vkCreateBuffer(vc.device, &bi, nullptr, &p.buffer) != VK_SUCCESS) return false;
            vkGetBufferMemoryRequirements(vc.device, p.buffer, &req);
        }
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        flags.pNext = nullptr;
        ai.pNext = &flags;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = vc.memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(vc.device, &ai, nullptr, &p.memory) != VK_SUCCESS) return false;
    }
    if (vkBindBufferMemory(vc.device, p.buffer, p.memory, 0) != VK_SUCCESS) return false;
    VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bdai.buffer = p.buffer;
    p.vk_bda = vkGetBufferDeviceAddress(vc.device, &bdai);
    return true;
}

void pool_initialize(GuestContext& c, GuestMemory& m) {  // NVNboolean (pool, builder)
    const PoolBuilder b = g_pool_builders[c.x[1]];
    Pool p{b.storage, b.size, 0, b.flags};
    p.virt = (b.flags & kPoolVirtual) != 0;
    if (!p.size || (!p.virt && !m.contains(p.storage, p.size))) fail(c, "memory pool with invalid storage");
    if (!p.virt) {
        // Release nvn_mutex() across vkCreateBuffer / vkAllocateMemory (host-memory import in driver) so
        // background SceneLoad/JobLoad pool allocations never stall main or Presentation Thread.
        bool created = false;
        {
            nvn::nvn_mutex().unlock();
            struct RelockGuard {
                ~RelockGuard() { nvn::nvn_mutex().lock(); }
            } relock;
            created = create_pool_memory(m, p);
        }
        if (!created) fail(c, "cannot create the Vulkan memory for a pool");
    }
    p.gpu_va = g_next_va;
    g_next_va += (p.size + kGpuVaAlign - 1) & ~(kGpuVaAlign - 1);
    if (const auto old_it = g_pools.find(c.x[0]); old_it != g_pools.end()) {
        for (Pool*& mp : g_pool_mru)
            if (mp == &old_it->second) mp = nullptr;
        on_pool_table_changed();
        const std::uint64_t old_va = old_it->second.gpu_va;
        std::erase_if(g_pool_ranges, [&](const PoolRange& r) { return r.start_va == old_va; });
    }
    auto ins = g_pools.insert_or_assign(c.x[0], std::move(p));
    Pool* ptr = &ins.first->second;
    const PoolRange nr{ptr->gpu_va, ptr->gpu_va + ptr->size, ptr};
    auto pos = std::upper_bound(g_pool_ranges.begin(), g_pool_ranges.end(), nr.start_va,
                                [](std::uint64_t v, const PoolRange& r) { return v < r.start_va; });
    g_pool_ranges.insert(pos, nr);
    c.x[0] = 1;
}
void erase_pool_textures(GuestAddr pool, std::uint64_t pool_gpu_va);
void mark_all_frames_idle(GuestMemory* m);
void retire_vulkan_resources(VkImage img, VkBuffer buf, VkDeviceMemory mem, std::vector<VkImageView> views);
void drain_retired_vulkan(bool force_all = false);
bool in_active_queue_submit();
VkCommandBuffer begin_or_get_setup_cb();
bool alloc_upload_staging(std::uint64_t bytes, std::uint64_t align, VkBuffer& out_buf, std::uint64_t& out_off,
                          void*& out_ptr);
const bool g_nvn_profile = [] { const char* v = std::getenv("ARMSVR_NVN_PROFILE"); return v && *v == '1'; }();
struct PerfWindow {
    std::atomic<std::uint64_t> submit_ns{0};
    std::atomic<std::uint64_t> submit_wait_ns{0};
    std::atomic<std::uint64_t> submit_rec_ns{0};
    std::atomic<std::uint64_t> submit_calls{0};
    std::atomic<std::uint64_t> wait_idle_ns{0};
    std::atomic<std::uint64_t> wait_idle_calls{0};
    std::atomic<std::uint64_t> xr_wait_ns{0};
    std::atomic<std::uint64_t> xr_wait_calls{0};
    std::atomic<std::uint64_t> present_ns{0};
    std::atomic<std::uint64_t> stereo_frames{0};
    std::atomic<std::uint64_t> stereo_interval_ns{0};
    std::atomic<std::uint64_t> stereo_interval_count{0};
    std::atomic<std::uint64_t> stereo_eye0_ns{0};
    std::atomic<std::uint64_t> stereo_eye1_ns{0};
    // Detailed per-frame profile counters (only populated when ARMSVR_NVN_PROFILE=1).
    std::uint64_t f_submit_ns = 0, f_present_ns = 0, f_ensure_img_ns = 0, f_upload_ns = 0, f_write_texels_ns = 0;
    std::uint64_t f_shader_ns = 0, f_pipe_ns = 0, f_pool_fin_ns = 0, f_tex_fin_ns = 0;
    std::uint64_t f_ensure_img_cnt = 0, f_upload_cnt = 0, f_write_texels_cnt = 0, f_shader_cnt = 0, f_pipe_cnt = 0;
    std::uint64_t f_tex_init_cnt = 0, f_tex_fin_cnt = 0, f_tex_cmp_cnt = 0, f_tex_reg_cnt = 0, f_pool_fin_cnt = 0;
    std::uint64_t f_buf_init_cnt = 0, f_buf_res_cnt = 0, f_map_base = 0;
} g_perf;
void log_nvn_slow_op(const char* op, double ms, double wait_ms = -1.0, double rec_ms = -1.0);

void poll_completed_frames(GuestMemory* m);
bool all_ring_slots_idle();
void destroy_vulkan_now(VkImage img, VkBuffer buf, VkDeviceMemory mem, const std::vector<VkImageView>& views);

void pool_finalize(GuestContext& c, GuestMemory&) {
    const auto t0 = g_nvn_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto it = g_pools.find(c.x[0]);
    if (it == g_pools.end()) return;
    const VkBuffer old_buf = it->second.buffer;
    const VkDeviceMemory old_mem = it->second.memory;
    it->second.buffer = VK_NULL_HANDLE;
    it->second.memory = VK_NULL_HANDLE;
    const std::uint64_t va = it->second.gpu_va;
    for (Pool*& mp : g_pool_mru)
        if (mp == &it->second) mp = nullptr;
    on_pool_table_changed();
    erase_pool_textures(c.x[0], va);
    std::erase_if(g_pool_ranges, [&](const PoolRange& r) { return r.start_va == va; });
    g_pools.erase(it);
    if (old_buf || old_mem) {
        bool destroy_unlocked = false;
        if (!in_active_queue_submit()) {
            poll_completed_frames(nullptr);
            destroy_unlocked = all_ring_slots_idle();
        }
        if (destroy_unlocked) {
            nvn::nvn_mutex().unlock();
            struct RelockGuard {
                ~RelockGuard() { nvn::nvn_mutex().lock(); }
            } relock;
            destroy_vulkan_now(VK_NULL_HANDLE, old_buf, old_mem, {});
        } else {
            retire_vulkan_resources(VK_NULL_HANDLE, old_buf, old_mem, {});
        }
    }
    if (g_nvn_profile) {
        const auto ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        g_perf.f_pool_fin_ns += ns;
        ++g_perf.f_pool_fin_cnt;
        log_nvn_slow_op("pool_finalize", static_cast<double>(ns) / 1e6);
    }
}
Pool& pool_of(GuestContext& c, GuestAddr pool) {
    auto it = g_pools.find(pool);
    if (it == g_pools.end()) fail(c, "unknown memory pool");
    return it->second;
}
// NVNboolean nvnMemoryPoolMapVirtual(virtual pool, int count, const NVNmappingRequest*):
// request = { physical pool*, int64 physical offset, int64 virtual offset, int64 size, int storage class } (40 bytes)
void pool_map_virtual(GuestContext& c, GuestMemory& m) {
    Pool& p = pool_of(c, c.x[0]);
    const std::uint64_t n = static_cast<std::uint32_t>(c.x[1]);
    if (!p.virt || n > 4096 || !m.contains(c.x[2], n * 40)) fail(c, "MapVirtual on a non-virtual pool or with a bad request list");
    for (std::uint64_t i = 0; i < n; ++i) {
        const GuestAddr r = c.x[2] + i * 40;
        const Pool::Mapping vm{m.read<std::uint64_t>(r), m.read<std::uint64_t>(r + 8), m.read<std::uint64_t>(r + 16), m.read<std::uint64_t>(r + 24)};
        if (vm.size > 0) {
            std::erase_if(p.maps, [&](const Pool::Mapping& prev) {
                return prev.size <= vm.size && prev.virt_off >= vm.virt_off &&
                       (prev.virt_off - vm.virt_off) <= (vm.size - prev.size);
            });
        }
        p.maps.push_back(vm);
    }
    c.x[0] = 1;
}
void pool_map(GuestContext& c, GuestMemory&) { ++nvn::stats().map_calls, c.x[0] = pool_of(c, c.x[0]).storage; }  // the CPU view is the guest storage
void pool_buffer_address(GuestContext& c, GuestMemory&) { c.x[0] = pool_of(c, c.x[0]).gpu_va; }
void pool_size(GuestContext& c, GuestMemory&) { c.x[0] = pool_of(c, c.x[0]).size; }
void pool_flags(GuestContext& c, GuestMemory&) { c.x[0] = pool_of(c, c.x[0]).flags; }

// ---- buffers: a (pool, offset, size) window -------------------------------------------------------------------
// Real Switch NVN stores buffer metadata inline in the 48-byte POD NVNbuffer object in guest RAM, and
// getters like nvnBufferGetAddress() (called unconditionally by agl::UniformBlock::dcbBind at 0x89f96ac
// before checking whether the shader location is -1) return 0 on uninitialized/finalized buffers rather
// than aborting. Embed a magic-tagged copy in guest RAM so bitwise-copied NVNbuffer structs also resolve.
struct BufferInfo { GuestAddr pool = 0; std::uint64_t offset = 0, size = 0; };
struct GuestNvnBuffer {
    std::uint64_t magic;
    std::uint64_t pool;
    std::uint64_t offset;
    std::uint64_t size;
    std::uint64_t gpu_va;
    std::uint64_t cpu_va;
};
static_assert(sizeof(GuestNvnBuffer) == 48);
constexpr std::uint64_t kNvnBufferMagic = 0x4E564E4242554631ull;  // "NVNBBUF1"
std::unordered_map<GuestAddr, BufferInfo> g_buffer_builders, g_buffers;
void buffer_builder_defaults(GuestContext& c, GuestMemory&) { g_buffer_builders[c.x[0]] = {}; }
void buffer_builder_storage(GuestContext& c, GuestMemory&) { g_buffer_builders[c.x[0]] = {c.x[1], c.x[2], c.x[3]}; }  // (b, pool, offset, size)
void buffer_initialize(GuestContext& c, GuestMemory& m) {
    const BufferInfo bi = g_buffer_builders[c.x[1]];
    g_buffers[c.x[0]] = bi;
    std::uint64_t gpu_va = 0, cpu_va = 0;
    if (const auto pit = g_pools.find(bi.pool); pit != g_pools.end()) {
        gpu_va = pit->second.gpu_va + bi.offset;
        cpu_va = pit->second.storage ? (pit->second.storage + bi.offset) : 0;
    }
    if (c.x[0] && m.contains(c.x[0], sizeof(GuestNvnBuffer))) {
        m.write(c.x[0], GuestNvnBuffer{kNvnBufferMagic, bi.pool, bi.offset, bi.size, gpu_va, cpu_va});
    }
    c.x[0] = 1;
}
void buffer_finalize(GuestContext& c, GuestMemory& m) {
    g_buffers.erase(c.x[0]);
    if (c.x[0] && m.contains(c.x[0], sizeof(std::uint64_t))) m.write<std::uint64_t>(c.x[0], 0ull);
}
bool resolve_buffer(GuestContext& c, GuestMemory& m, GuestAddr addr, BufferInfo& out,
                    std::uint64_t* out_gpu_va = nullptr, std::uint64_t* out_cpu_va = nullptr) {
    if (const auto it = g_buffers.find(addr); it != g_buffers.end()) {
        out = it->second;
        if (out_gpu_va || out_cpu_va) {
            if (const auto pit = g_pools.find(out.pool); pit != g_pools.end()) {
                if (out_gpu_va) *out_gpu_va = pit->second.gpu_va + out.offset;
                if (out_cpu_va) *out_cpu_va = pit->second.storage ? (pit->second.storage + out.offset) : 0;
            } else {
                if (out_gpu_va) *out_gpu_va = 0;
                if (out_cpu_va) *out_cpu_va = 0;
            }
        }
        return true;
    }
    if (addr >= 0x100000ull && m.is_readable(addr, sizeof(GuestNvnBuffer))) {
        const GuestNvnBuffer gb = m.read<GuestNvnBuffer>(addr);
        if (gb.magic == kNvnBufferMagic) {
            out = {gb.pool, gb.offset, gb.size};
            g_buffers[addr] = out;
            if (out_gpu_va || out_cpu_va) {
                if (const auto pit = g_pools.find(out.pool); pit != g_pools.end()) {
                    if (out_gpu_va) *out_gpu_va = pit->second.gpu_va + out.offset;
                    if (out_cpu_va) *out_cpu_va = pit->second.storage ? (pit->second.storage + out.offset) : 0;
                } else {
                    if (out_gpu_va) *out_gpu_va = gb.gpu_va;
                    if (out_cpu_va) *out_cpu_va = gb.cpu_va;
                }
            }
            return true;
        }
    }
    static std::uint32_t miss_logs = 0;
    if (miss_logs++ < 8u) {
        log("nvn: buffer query on unknown/uninitialized NVNbuffer 0x%llx (pc=0x%llx, lr=0x%llx) -> 0",
            static_cast<unsigned long long>(addr), static_cast<unsigned long long>(c.pc),
            static_cast<unsigned long long>(c.x[30]));
    }
    return false;
}
void buffer_map(GuestContext& c, GuestMemory& m) {
    BufferInfo b{};
    std::uint64_t cpu_va = 0;
    c.x[0] = resolve_buffer(c, m, c.x[0], b, nullptr, &cpu_va) ? cpu_va : 0;
}
void buffer_address(GuestContext& c, GuestMemory& m) {
    BufferInfo b{};
    std::uint64_t gpu_va = 0;
    c.x[0] = resolve_buffer(c, m, c.x[0], b, &gpu_va, nullptr) ? gpu_va : 0;
}
void buffer_size(GuestContext& c, GuestMemory& m) {
    BufferInfo b{};
    c.x[0] = resolve_buffer(c, m, c.x[0], b) ? b.size : 0;
}
void buffer_pool(GuestContext& c, GuestMemory& m) {
    BufferInfo b{};
    c.x[0] = resolve_buffer(c, m, c.x[0], b) ? b.pool : 0;
}
void buffer_offset(GuestContext& c, GuestMemory& m) {
    BufferInfo b{};
    c.x[0] = resolve_buffer(c, m, c.x[0], b) ? b.offset : 0;
}

// ---- textures --------------------------------------------------------------------------------------------
// NVN format numbers (nvn.h, written from memory): the order of the enum is certain from RGBA8 = 0x25 (the display
// buffers) onwards being consistent with what the game does; each further entry is confirmed as the game uses it.
// 0x51 and up (single-channel conversions, ETC, ASTC...) stop the guest with the number: desktop GPUs lack
// ETC/ASTC, so they need a decode path rather than a mapping.
constexpr VkFormat kFormats[] = {
    VK_FORMAT_UNDEFINED,                                                                                        // 0x00 NONE
    VK_FORMAT_R8_UNORM, VK_FORMAT_R8_SNORM, VK_FORMAT_R8_UINT, VK_FORMAT_R8_SINT,                               // 0x01 R8..
    VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16_UNORM, VK_FORMAT_R16_SNORM, VK_FORMAT_R16_UINT, VK_FORMAT_R16_SINT,    // 0x05 R16..
    VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_UINT, VK_FORMAT_R32_SINT,                                               // 0x0A R32..
    VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_SNORM, VK_FORMAT_R8G8_UINT, VK_FORMAT_R8G8_SINT,                       // 0x0D RG8..
    VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16G16_UNORM, VK_FORMAT_R16G16_SNORM, VK_FORMAT_R16G16_UINT,
    VK_FORMAT_R16G16_SINT,                                                                                      // 0x11 RG16..
    VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32_UINT, VK_FORMAT_R32G32_SINT,                                      // 0x16 RG32..
    VK_FORMAT_R8G8B8_UNORM, VK_FORMAT_R8G8B8_SNORM, VK_FORMAT_R8G8B8_UINT, VK_FORMAT_R8G8B8_SINT,               // 0x19 RGB8..
    VK_FORMAT_R16G16B16_SFLOAT, VK_FORMAT_R16G16B16_UNORM, VK_FORMAT_R16G16B16_SNORM, VK_FORMAT_R16G16B16_UINT,
    VK_FORMAT_R16G16B16_SINT,                                                                                   // 0x1D RGB16..
    VK_FORMAT_R32G32B32_SFLOAT, VK_FORMAT_R32G32B32_UINT, VK_FORMAT_R32G32B32_SINT,                             // 0x22 RGB32..
    VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SNORM, VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_SINT,       // 0x25 RGBA8..
    VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_UNORM, VK_FORMAT_R16G16B16A16_SNORM,
    VK_FORMAT_R16G16B16A16_UINT, VK_FORMAT_R16G16B16A16_SINT,                                                   // 0x29 RGBA16..
    VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_UINT, VK_FORMAT_R32G32B32A32_SINT,                    // 0x2E RGBA32..
    VK_FORMAT_S8_UINT, VK_FORMAT_D16_UNORM, VK_FORMAT_X8_D24_UNORM_PACK32, VK_FORMAT_D32_SFLOAT,                // 0x31 STENCIL8, DEPTH16/24/32F
    VK_FORMAT_D32_SFLOAT_S8_UINT,                                                                               // 0x35 D24S8 (Vulkan D24S8 is not universal)
    VK_FORMAT_D32_SFLOAT_S8_UINT,                                                                               // 0x36 D32FS8
    VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_SRGB,                                                           // 0x37 RGBX8_SRGB, 0x38 RGBA8_SRGB
    VK_FORMAT_R4G4B4A4_UNORM_PACK16, VK_FORMAT_R5G5B5A1_UNORM_PACK16, VK_FORMAT_R5G5B5A1_UNORM_PACK16,
    VK_FORMAT_R5G6B5_UNORM_PACK16,                                                                              // 0x39 RGBA4, RGB5, RGB5A1, RGB565
    VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_A2B10G10R10_UINT_PACK32, VK_FORMAT_B10G11R11_UFLOAT_PACK32,
    VK_FORMAT_E5B9G9R9_UFLOAT_PACK32,                                                                           // 0x3D..0x40
    VK_FORMAT_BC1_RGB_UNORM_BLOCK, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_FORMAT_BC2_UNORM_BLOCK, VK_FORMAT_BC3_UNORM_BLOCK,
    VK_FORMAT_BC1_RGB_SRGB_BLOCK, VK_FORMAT_BC1_RGBA_SRGB_BLOCK, VK_FORMAT_BC2_SRGB_BLOCK, VK_FORMAT_BC3_SRGB_BLOCK,  // 0x41..0x48 DXT
    VK_FORMAT_BC4_UNORM_BLOCK, VK_FORMAT_BC4_SNORM_BLOCK, VK_FORMAT_BC5_UNORM_BLOCK, VK_FORMAT_BC5_SNORM_BLOCK,  // 0x49..0x4C RGTC
    VK_FORMAT_BC7_UNORM_BLOCK, VK_FORMAT_BC7_SRGB_BLOCK, VK_FORMAT_BC6H_SFLOAT_BLOCK, VK_FORMAT_BC6H_UFLOAT_BLOCK,  // 0x4D..0x50 BPTC
    VK_FORMAT_R8_USCALED, VK_FORMAT_R8_SSCALED, VK_FORMAT_R16_USCALED, VK_FORMAT_R16_SSCALED,                   // 0x51..0x54 R8/16 UI2F/I2F
    VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED,                                                                   // 0x55..0x56 R32 UI2F/I2F
    VK_FORMAT_R8G8_USCALED, VK_FORMAT_R8G8_SSCALED, VK_FORMAT_R16G16_USCALED, VK_FORMAT_R16G16_SSCALED,         // 0x57..0x5A RG8/16 UI2F/I2F
    VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED,                                                                   // 0x5B..0x5C RG32 UI2F/I2F
    VK_FORMAT_R8G8B8_USCALED, VK_FORMAT_R8G8B8_SSCALED, VK_FORMAT_R16G16B16_USCALED, VK_FORMAT_R16G16B16_SSCALED, // 0x5D..0x60 RGB8/16 UI2F/I2F
    VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED,                                                                   // 0x61..0x62 RGB32 UI2F/I2F
    VK_FORMAT_R8G8B8A8_USCALED, VK_FORMAT_R8G8B8A8_SSCALED, VK_FORMAT_R16G16B16A16_USCALED, VK_FORMAT_R16G16B16A16_SSCALED, // 0x63..0x66 RGBA8/16 UI2F/I2F
    VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED,                                                                   // 0x67..0x68 RGBA32 UI2F/I2F
    VK_FORMAT_A2B10G10R10_SNORM_PACK32, VK_FORMAT_A2B10G10R10_SINT_PACK32,                                      // 0x69..0x6A RGB10A2SN, RGB10A2I
    VK_FORMAT_A2B10G10R10_USCALED_PACK32, VK_FORMAT_A2B10G10R10_SSCALED_PACK32,                                 // 0x6B..0x6C RGB10A2 UI2F/I2F
    // 0x6D..0x94 ASTC (40 formats)
    VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED,
    VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED,
    VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED,
    VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED,
    VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED,
    VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED,
    VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED,
    VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED,
    VK_FORMAT_B5G6R5_UNORM_PACK16, VK_FORMAT_B5G5R5A1_UNORM_PACK16, VK_FORMAT_B5G5R5A1_UNORM_PACK16,            // 0x95..0x97 RGB565, BGR5, BGR5A1
    VK_FORMAT_B4G4R4A4_UNORM_PACK16,                                                                            // 0x98 A4BGR4
    VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_B8G8R8A8_SRGB,       // 0x99..0x9C BGRX8, BGRA8, BGRX8_SRGB, BGRA8_SRGB
    VK_FORMAT_R8G8B8A8_UNORM,                                                                                   // 0x9D RGBX8
};
static_assert(std::size(kFormats) == 0x9E, "NVN format table out of step with the enum");
VkFormat vk_format(std::uint32_t nvn) { return nvn < std::size(kFormats) ? kFormats[nvn] : VK_FORMAT_UNDEFINED; }
bool is_depth_stencil(VkFormat f) {
    return f == VK_FORMAT_S8_UINT || f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_X8_D24_UNORM_PACK32 || f == VK_FORMAT_D32_SFLOAT ||
           f == VK_FORMAT_D32_SFLOAT_S8_UINT;
}
bool is_compressed(VkFormat f) { return f >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && f <= VK_FORMAT_BC7_SRGB_BLOCK; }
VkImageAspectFlags aspect_of(VkFormat f) {
    if (f == VK_FORMAT_S8_UINT) return VK_IMAGE_ASPECT_STENCIL_BIT;
    if (f == VK_FORMAT_D32_SFLOAT_S8_UINT) return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    return is_depth_stencil(f) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
}
// NVNtextureTarget (nvn.h from memory; only 2D is relied on by the display buffers).
enum : std::uint32_t { kTarget1D = 0, kTarget2D = 1, kTarget3D = 2, kTarget1DArray = 3, kTarget2DArray = 4, kTargetCube = 8, kTargetCubeArray = 9 };

struct TexBuilder {
    std::uint32_t flags = 0, target = kTarget2D, format = 0, levels = 1, samples = 0;
    std::uint32_t width = 1, height = 1, depth = 1, stride = 0;
    std::array<std::uint8_t, 4> swizzle = {2, 3, 4, 5};
    GuestAddr pool = 0;
    std::uint64_t offset = 0;
    GuestAddr packaged = 0;  // nvnTextureBuilderSetPackagedTextureData: the game's pre-baked texture description
    std::uint32_t block_height_log2 = 0;
    bool has_packaged_layout = false;
    bool operator==(const TexBuilder&) const = default;
};
struct Texture {
    TexBuilder desc;
    std::uint32_t tex_id = 0;
    std::uint64_t pool_gpu_va = 0;  // unique monotonic GPU VA of the pool instance at initialize time
    VkImage image = VK_NULL_HANDLE;  // created on first use (ensure_image): the game makes thousands of textures
    struct ViewKey {
        VkImageViewType vt = VK_IMAGE_VIEW_TYPE_2D;
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        std::uint32_t base_mip = 0, mip_count = 1, base_layer = 0, layer_count = 1;
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        std::array<std::uint8_t, 4> swizzle = {2, 3, 4, 5};
        auto operator<=>(const ViewKey&) const = default;
    };
    std::map<ViewKey, VkImageView> views;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    std::uint32_t vk_levels = 1, vk_layers = 1;  // as created
    std::uint32_t vk_width = 1, vk_height = 1;   // physical Vulkan extent (may be scaled vs desc.width/height)
    std::uint32_t res_scale_q = 4;               // 4 = 1.0x, 5 = 1.25x, 6 = 1.5x, 8 = 2.0x
    std::uint64_t last_zero_probe_submit = 0;
    bool contents = false;      // texels loaded from guest memory, or written by an executed command: never reloaded
    bool cpu_uploaded = false;  // true once populated from CPU texel writes/uploads (kept at 1x)
    bool is_window_tex = false; // part of an NVNwindow swapchain
    Texture() = default;
    Texture(const Texture&) = delete;
    Texture& operator=(const Texture&) = delete;
    ~Texture() {
        if (image && context().device) {
            const bool do_prof = g_nvn_profile && nvn::stats().presents > 700;
            const auto t0 = do_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (is_window_tex) {
                {
                    std::lock_guard<std::mutex> qlk(vk::queue_mutex());
                    vkDeviceWaitIdle(context().device);
                }
                for (const auto& [_, v] : views)
                    if (v) vkDestroyImageView(context().device, v, nullptr);
                vkDestroyImage(context().device, image, nullptr);
                vkFreeMemory(context().device, memory, nullptr);
            } else {
                std::vector<VkImageView> old_views;
                old_views.reserve(views.size());
                for (const auto& [_, v] : views)
                    if (v) old_views.push_back(v);
                retire_vulkan_resources(image, VK_NULL_HANDLE, memory, std::move(old_views));
            }
            views.clear();
            image = VK_NULL_HANDLE;
            memory = VK_NULL_HANDLE;
            if (do_prof) {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                log_nvn_slow_op("texture_destroy", ms);
            }
        }
    }
};
struct PoolTexKey {
    std::uint64_t pool_gpu_va = 0;
    std::uint64_t offset = 0;
    std::uint32_t width = 0, height = 0, depth = 0, format = 0, target = 0, levels = 0, stride = 0;
    auto operator<=>(const PoolTexKey&) const = default;
};
std::unordered_map<GuestAddr, TexBuilder> g_tex_builders;
std::unordered_map<GuestAddr, std::shared_ptr<Texture>> g_textures;
std::unordered_map<std::uint32_t, std::shared_ptr<Texture>> g_tex_by_id;
std::uint32_t g_next_tex_id = 1;
std::map<PoolTexKey, std::shared_ptr<Texture>> g_pool_textures;

std::shared_ptr<Texture> find_texture(GuestMemory& m, GuestAddr addr) {
    if (!addr) return nullptr;
    if (m.contains(addr, 8)) {
        const std::uint64_t tag = m.read<std::uint64_t>(addr);
        if ((tag >> 32) == 0x4E564E54u)
            if (const auto it = g_tex_by_id.find(static_cast<std::uint32_t>(tag)); it != g_tex_by_id.end()) return it->second;
    }
    if (const auto it = g_textures.find(addr); it != g_textures.end()) return it->second;
    return nullptr;
}

void tex_builder_defaults(GuestContext& c, GuestMemory&) { g_tex_builders[c.x[0]] = {}; }
void tex_builder_flags(GuestContext& c, GuestMemory&) { g_tex_builders[c.x[0]].flags = static_cast<std::uint32_t>(c.x[1]); }
void tex_builder_target(GuestContext& c, GuestMemory&) { g_tex_builders[c.x[0]].target = static_cast<std::uint32_t>(c.x[1]); }
void tex_builder_format(GuestContext& c, GuestMemory&) { g_tex_builders[c.x[0]].format = static_cast<std::uint32_t>(c.x[1]); }
void tex_builder_levels(GuestContext& c, GuestMemory&) { g_tex_builders[c.x[0]].levels = std::max<std::uint32_t>(1, static_cast<std::uint32_t>(c.x[1])); }
void tex_builder_samples(GuestContext& c, GuestMemory&) { g_tex_builders[c.x[0]].samples = static_cast<std::uint32_t>(c.x[1]); }
void tex_builder_depth(GuestContext& c, GuestMemory&) { g_tex_builders[c.x[0]].depth = std::max<std::uint32_t>(1, static_cast<std::uint32_t>(c.x[1])); }
void tex_builder_width(GuestContext& c, GuestMemory&) { g_tex_builders[c.x[0]].width = static_cast<std::uint32_t>(c.x[1]); }
void tex_builder_height(GuestContext& c, GuestMemory&) { g_tex_builders[c.x[0]].height = static_cast<std::uint32_t>(c.x[1]); }
void tex_builder_size1d(GuestContext& c, GuestMemory&) {
    auto& b = g_tex_builders[c.x[0]];
    b.width = static_cast<std::uint32_t>(c.x[1]), b.height = 1;
}
void tex_builder_size2d(GuestContext& c, GuestMemory&) {
    auto& b = g_tex_builders[c.x[0]];
    b.width = static_cast<std::uint32_t>(c.x[1]), b.height = static_cast<std::uint32_t>(c.x[2]);
}
void tex_builder_size3d(GuestContext& c, GuestMemory&) {
    auto& b = g_tex_builders[c.x[0]];
    b.width = static_cast<std::uint32_t>(c.x[1]), b.height = static_cast<std::uint32_t>(c.x[2]);
    b.depth = std::max<std::uint32_t>(1, static_cast<std::uint32_t>(c.x[3]));
}
void tex_builder_storage(GuestContext& c, GuestMemory&) {  // (builder, pool, offset)
    auto& b = g_tex_builders[c.x[0]];
    b.pool = c.x[1], b.offset = c.x[2];
}
// (builder, const void* data): the texel data baked offline, in Maxwell's block-linear (GOB-swizzled) layout; NVN
// copies it into the texture's storage at Initialize. Kept as a pointer: the upload to the VkImage will de-swizzle it.
void tex_builder_packaged(GuestContext& c, GuestMemory&) { g_tex_builders[c.x[0]].packaged = c.x[1]; }
void tex_builder_packaged_layout(GuestContext& c, GuestMemory& m) {
    auto& b = g_tex_builders[c.x[0]];
    if (c.x[1] && m.contains(c.x[1], 8)) {
        b.block_height_log2 = m.read<std::uint8_t>(c.x[1]) & 7u;
        b.has_packaged_layout = true;
    } else {
        b.block_height_log2 = 0;
        b.has_packaged_layout = false;
    }
}
void tex_builder_stride(GuestContext& c, GuestMemory&) {
    g_tex_builders[c.x[0]].stride = static_cast<std::uint32_t>(c.x[1]);
}
void tex_builder_swizzle(GuestContext& c, GuestMemory&) {
    auto& b = g_tex_builders[c.x[0]];
    for (int k = 0; k < 4; ++k) b.swizzle[k] = static_cast<std::uint8_t>(c.x[1 + k] & 7);
}
// Bytes per texel (or per 4x4 block from DXT on) of each NVN format, in the enum order of kFormats.
std::uint32_t format_bytes(std::uint32_t f) {
    struct Run { std::uint32_t last, bytes; };
    static constexpr Run runs[] = {{0x00, 4}, {0x04, 1}, {0x09, 2}, {0x0C, 4}, {0x10, 2}, {0x15, 4}, {0x18, 8}, {0x1C, 3}, {0x21, 6},
                                   {0x24, 12}, {0x28, 4}, {0x2D, 8}, {0x30, 16}, {0x31, 1}, {0x32, 2}, {0x35, 4}, {0x36, 8}, {0x38, 4},
                                   {0x3C, 2}, {0x40, 4}, {0x42, 8}, {0x44, 16}, {0x46, 8}, {0x48, 16}, {0x4A, 8}, {0x50, 16},
                                   {0x52, 1}, {0x54, 2}, {0x56, 4}, {0x58, 2}, {0x5A, 4}, {0x5C, 8}, {0x5E, 3}, {0x60, 6}, {0x62, 12},
                                   {0x64, 4}, {0x66, 8}, {0x68, 16}, {0x6C, 4}, {0x94, 16}, {0x98, 2}, {0x9D, 4}};
    for (const Run& r : runs)
        if (f <= r.last) return r.bytes;
    return 16;
}
// The game reserves this much room in its pool, and sizes its own heaps from it, so it must be close to what NVN
// reports on hardware: Maxwell block-linear storage, rows padded to GOBs (64 bytes x 8 rows) per mip level.
// shortcut: block height is not modelled (real storage rounds rows up to 8 << block-height-log2 GOB rows).
std::uint64_t builder_storage_size(const TexBuilder& b) {
    const std::uint32_t bytes = format_bytes(b.format), block = is_compressed(vk_format(b.format)) ? 4 : 1;
    std::uint64_t total = 0;
    for (std::uint32_t l = 0; l < b.levels; ++l) {
        const std::uint64_t w = (std::max(1u, b.width >> l) + block - 1) / block, h = (std::max(1u, b.height >> l) + block - 1) / block;
        total += ((w * bytes + 63) & ~63ull) * ((h + 7) & ~7ull) * std::max(1u, b.depth);
    }
    return (total + 0xFFF) & ~0xFFFull;
}
void tex_builder_storage_size(GuestContext& c, GuestMemory&) { c.x[0] = builder_storage_size(g_tex_builders[c.x[0]]); }
void tex_builder_storage_alignment(GuestContext& c, GuestMemory&) { c.x[0] = 0x1000; }

void texture_initialize(GuestContext& c, GuestMemory& m) {  // NVNboolean (texture, builder)
    if (g_nvn_profile) ++g_perf.f_tex_init_cnt;
    const TexBuilder& d = g_tex_builders[c.x[1]];
    const bool known = vk_format(d.format) != VK_FORMAT_UNDEFINED;
    if (!known && !(d.format == 0 && d.packaged)) {  // a packaged texture may carry its own format
        char buf[64];
        std::snprintf(buf, sizeof buf, "unknown NVN texture format 0x%x", d.format);
        fail(c, buf);
    }
    const auto pit = d.pool ? g_pools.find(d.pool) : g_pools.end();
    const std::uint64_t pva = (pit != g_pools.end()) ? pit->second.gpu_va : 0;
    std::shared_ptr<Texture> t;
    if (d.pool && pva && !d.packaged && !d.has_packaged_layout) {
        const PoolTexKey key{pva, d.offset, d.width, d.height, d.depth, d.format, d.target, d.levels, d.stride};
        auto& slot = g_pool_textures[key];
        if (!slot) {
            slot = std::make_shared<Texture>();
            slot->desc = d;
            slot->pool_gpu_va = pva;
        } else {
            slot->last_zero_probe_submit = 0;
        }
        t = slot;
    } else {
        t = std::make_shared<Texture>();
        t->desc = d;
        t->pool_gpu_va = pva;
    }
    if (t->tex_id == 0) t->tex_id = g_next_tex_id++;
    const std::uint32_t id = t->tex_id;
    g_tex_by_id[id] = t;
    if (m.contains(c.x[0], 8)) m.write<std::uint64_t>(c.x[0], 0x4E564E5400000000ull | id);
    g_textures[c.x[0]] = std::move(t);  // the VkImage is made when something needs it
    c.x[0] = 1;
}
Texture& texture_of(GuestContext& c, GuestAddr t);
std::uint32_t g_active_res_scale_q = 0;
std::atomic<std::uint32_t> g_vr_res_scale_q{0u};  // 0 = desktop setting; >= 4 = explicit VR quarter-scale (5 = 1.25x)
std::uint32_t effective_res_scale_q() {
    const std::uint32_t vr_q = g_vr_res_scale_q.load(std::memory_order_relaxed);
    if (vr_q >= 4u) return std::clamp(vr_q, 4u, 12u);
    return std::clamp(host_resolution_scale_num() * 2u, 4u, 12u);
}
bool is_integer_format(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT: case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT:
        case VK_FORMAT_R8G8B8_UINT: case VK_FORMAT_R8G8B8_SINT: case VK_FORMAT_R16G16B16_UINT: case VK_FORMAT_R16G16B16_SINT:
        case VK_FORMAT_R32G32B32_UINT: case VK_FORMAT_R32G32B32_SINT: case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_R32G32B32A32_SINT: case VK_FORMAT_A2B10G10R10_UINT_PACK32: case VK_FORMAT_A2B10G10R10_SINT_PACK32:
        case VK_FORMAT_S8_UINT:
            return true;
        default: return false;
    }
}
bool can_scale_texture(const Texture& t) {
    const VkFormat f = vk_format(t.desc.format);
    return nvn::is_scalable_render_target(t.desc.target, t.desc.width, t.desc.height, is_compressed(f), t.desc.packaged != 0,
                                          t.desc.has_packaged_layout, t.desc.stride, t.cpu_uploaded, is_integer_format(f));
}
void invalidate_all_tex_slot_views();
void reset_texture_to_unscaled(Texture& t) {
    if (!t.image || t.res_scale_q <= 4u || t.is_window_tex) return;
    invalidate_all_tex_slot_views();
    std::vector<VkImageView> old_views;
    old_views.reserve(t.views.size());
    for (const auto& [_, v] : t.views)
        if (v) old_views.push_back(v);
    t.views.clear();
    retire_vulkan_resources(t.image, VK_NULL_HANDLE, t.memory, std::move(old_views));
    t.image = VK_NULL_HANDLE;
    t.memory = VK_NULL_HANDLE;
    t.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    t.vk_width = t.desc.width;
    t.vk_height = t.desc.height;
    t.res_scale_q = 4u;
}
void ensure_image(GuestContext& c, Texture& t, bool skip_clear = false) {
    if (t.image) return;
    const auto t0 = g_nvn_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto& vc = context();
    if (g_active_res_scale_q == 0) g_active_res_scale_q = effective_res_scale_q();
    const VkFormat fmt = vk_format(t.desc.format);
    if (fmt == VK_FORMAT_UNDEFINED) fail(c, "texture used before its packaged format is decoded");
    const std::uint32_t target = t.desc.target;
    const bool is3d = target == kTarget3D, cube = target == kTargetCube || target == kTargetCubeArray;
    const bool array = target == kTarget1DArray || target == kTarget2DArray;
    const std::uint32_t max_img_dim = vc.props.limits.maxImageDimension2D ? vc.props.limits.maxImageDimension2D : 16384u;
    const std::uint32_t scale_q = can_scale_texture(t) ? g_active_res_scale_q : 4u;
    const std::uint32_t phys_w = nvn::scale_dimension_q(t.desc.width, scale_q, max_img_dim);
    const std::uint32_t phys_h =
        (target == kTarget1D || target == kTarget1DArray) ? 1u : nvn::scale_dimension_q(t.desc.height, scale_q, max_img_dim);
    VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ii.imageType = is3d ? VK_IMAGE_TYPE_3D : target == kTarget1D || target == kTarget1DArray ? VK_IMAGE_TYPE_1D : VK_IMAGE_TYPE_2D;
    ii.format = fmt;
    ii.extent = {phys_w, phys_h, is3d ? t.desc.depth : 1};
    t.vk_width = phys_w;
    t.vk_height = phys_h;
    t.res_scale_q = scale_q;
    ii.mipLevels = nvn::texture_mip_count(t.desc.levels, ii.extent.width, ii.extent.height, ii.extent.depth);
    ii.arrayLayers = (cube || array) ? nvn::texture_layer_count(target, t.desc.depth) : 1u;
    if (cube || (target == kTarget2DArray && ii.arrayLayers >= 6 && ii.extent.width == ii.extent.height))
        ii.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    if (is3d && !is_compressed(fmt) && !is_depth_stencil(fmt)) ii.flags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
    if (!is_depth_stencil(fmt)) ii.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;  // allows UNORM <-> SRGB NVNtextureViews
    ii.samples = VK_SAMPLE_COUNT_1_BIT;  // shortcut: multisampled targets are created single-sample until they are translated
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (is_depth_stencil(fmt)) ii.usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    else if (!is_compressed(fmt)) ii.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(vc.device, &ii, nullptr, &t.image) != VK_SUCCESS) {
        char buf[96];
        std::snprintf(buf, sizeof buf, "vkCreateImage failed for NVN format 0x%x (%ux%u)", t.desc.format, t.desc.width, t.desc.height);
        fail(c, buf);
    }
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(vc.device, t.image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = vc.memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    // shortcut: one vkAllocateMemory per image; the driver limit is ~4096 allocations, so sub-allocate when textures are really used.
    if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(vc.device, &ai, nullptr, &t.memory) != VK_SUCCESS ||
        vkBindImageMemory(vc.device, t.image, t.memory, 0) != VK_SUCCESS)
        fail(c, "cannot allocate texture memory");
    t.vk_levels = ii.mipLevels, t.vk_layers = ii.arrayLayers;
    const VkImageAspectFlags aspect = aspect_of(fmt);
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(vc.physical, fmt, &fp);
    const bool zero_clear =
        !skip_clear && !is_depth_stencil(fmt) && !is_compressed(fmt) && (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_TRANSFER_DST_BIT);
    const bool depth_clear = !skip_clear && is_depth_stencil(fmt) && (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_TRANSFER_DST_BIT);
    const bool do_clear = zero_clear || depth_clear;
    auto record_init = [&](VkCommandBuffer cb, bool emit_post_barrier) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.dstAccessMask = (do_clear || skip_clear) ? VK_ACCESS_TRANSFER_WRITE_BIT
                                                   : (VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = t.image;
        b.subresourceRange = {aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             (do_clear || skip_clear) ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b);
        if (zero_clear) {
            const VkClearColorValue zero{};
            vkCmdClearColorImage(cb, t.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &b.subresourceRange);
        } else if (depth_clear) {
            const VkClearDepthStencilValue ds_zero{1.0f, 0};
            vkCmdClearDepthStencilImage(cb, t.image, VK_IMAGE_LAYOUT_GENERAL, &ds_zero, 1, &b.subresourceRange);
        }
        if (emit_post_barrier && do_clear) {
            b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                                 nullptr, 1, &b);
        }
    };
    if (in_active_queue_submit()) {
        // Record into the frame's async setup_cb (submitted right before slot.cb with a single transfer->all barrier).
        record_init(begin_or_get_setup_cb(), false);
    } else {
        vc.one_shot([&](VkCommandBuffer cb) { record_init(cb, true); });
    }
    t.layout = VK_IMAGE_LAYOUT_GENERAL;
    if (g_nvn_profile) {
        const auto ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        g_perf.f_ensure_img_ns += ns;
        ++g_perf.f_ensure_img_cnt;
        log_nvn_slow_op("ensure_image", static_cast<double>(ns) / 1e6);
    }
}
Texture& texture_of(GuestContext& c, GuestAddr t) {
    auto it = g_textures.find(t);
    if (it == g_textures.end()) fail(c, "unknown texture");
    return *it->second;
}
void texture_write_texels(GuestContext& c, GuestMemory& m, GuestAddr obj, bool strided);
// Shared handler of every other nvnTexture* / nvnTextureBuilder* queries (Get*), Finalize and the texel transfers.
void texture_query(GuestContext& c, GuestMemory& m, const std::string& name) {
    const bool builder = name.rfind("nvnTextureBuilder", 0) == 0;
    const std::string rest = name.substr(builder ? 17 : 10);
    const GuestAddr obj = c.x[0];
    const GuestAddr out[4] = {c.x[1], c.x[2], c.x[3], c.x[4]};
    c.x[0] = 0;
    TexBuilder* d = nullptr;
    std::shared_ptr<Texture> hold;
    if (builder) d = &g_tex_builders[obj];
    else {
        hold = find_texture(m, obj);
        if (hold) d = &hold->desc;
    }
    if (rest == "Finalize") {
        if (g_nvn_profile) {
            const auto t0 = std::chrono::steady_clock::now();
            g_textures.erase(obj);
            g_perf.f_tex_fin_ns += static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
            ++g_perf.f_tex_fin_cnt;
        } else {
            g_textures.erase(obj);
        }
    } else if (rest == "Compare") {
        if (g_nvn_profile) ++g_perf.f_tex_cmp_cnt;
        const std::shared_ptr<Texture> other = find_texture(m, out[0]);
        if (hold && other) {
            c.x[0] = (hold.get() == other.get() ||
                      (hold->pool_gpu_va == other->pool_gpu_va && hold->desc == other->desc))
                         ? 1u
                         : 0u;
        } else {
            c.x[0] = (!hold && !other) ? 1u : 0u;
        }
    } else if (rest == "WriteTexels" || rest == "WriteTexelsStrided") {
        const auto t0 = g_nvn_profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        texture_write_texels(c, m, obj, rest == "WriteTexelsStrided");
        if (g_nvn_profile) {
            g_perf.f_write_texels_ns += static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
            ++g_perf.f_write_texels_cnt;
        }
    } else if (d && rest.rfind("Get", 0) == 0) {
        const std::string prop = rest.substr(3);
        if (prop == "Width") c.x[0] = d->width;
        else if (prop == "Height") c.x[0] = d->height;
        else if (prop == "Depth") c.x[0] = d->depth;
        else if (prop == "Levels") c.x[0] = d->levels;
        else if (prop == "Format") c.x[0] = d->format;
        else if (prop == "Target") c.x[0] = d->target;
        else if (prop == "Samples") c.x[0] = d->samples;
        else if (prop == "Flags") c.x[0] = d->flags;
        else if (prop == "Stride") c.x[0] = d->stride;
        else if (prop == "MemoryPool") c.x[0] = d->pool;
        else if (prop == "MemoryOffset") c.x[0] = d->offset;
        else if (prop == "PackagedTextureData") c.x[0] = d->packaged;
        else if (prop == "Swizzle") {
            for (int k = 0; k < 4; ++k)
                if (out[k] && m.contains(out[k], 4)) m.write<std::int32_t>(out[k], d->swizzle[k]);
        }
        else if (prop == "StorageSize") c.x[0] = builder_storage_size(*d);
        else if (prop == "TextureAddress") c.x[0] = g_pools.count(d->pool) ? g_pools[d->pool].gpu_va + d->offset : 0;
    }
}

// ---- window (swapchain of game textures) ------------------------------------------------------------------
struct WindowBuilder { GuestAddr native = 0; std::vector<GuestAddr> textures; std::uint32_t interval = 1; };
struct Window {
    std::vector<GuestAddr> textures;
    std::vector<std::uint64_t> last_present_serial;
    std::uint32_t interval = 1, next = 0, current_acquired = 0;
    std::int32_t crop[4] = {};
    bool has_crop = false;
    std::unique_ptr<vk::PresentTarget> target;
};
std::unordered_map<GuestAddr, WindowBuilder> g_window_builders;
std::unordered_map<GuestAddr, Window> g_windows;
GuestAddr g_primary_window = 0;
std::uint32_t g_primary_win_log_w = 0, g_primary_win_log_h = 0;
std::uint32_t g_primary_crop_log_w = 0, g_primary_crop_log_h = 0;

enum class Op : std::uint8_t {
    Other, SetRenderTargets, SetViewport, SetViewports, SetScissor, SetScissors, ClearColor, ClearDepthStencil,
    CopyBufferToTexture, CopyTextureToBuffer, CopyTextureToTexture, SetCopyRowStride, SetCopyImageStride,
    SetTexturePool, SetSamplerPool, BindTexture, BindTextures, BindProgram, BindUniformBuffer, BindStorageBuffer,
    UpdateUniformBuffer, BindVertexBuffer, BindVertexBuffers, BindVertexAttribState, BindVertexStreamState,
    BindBlendState, BindColorState, BindChannelMaskState, BindDepthStencilState, BindPolygonState,
    SetPolygonOffsetClamp, SetBlendColor,
    SetStencilValueMask, SetStencilMask, SetStencilRef, ResetCounter, ReportCounter,
    FenceSync, Barrier, Draw, CallCommands
};
enum class DrawKind : std::uint8_t {
    Other, Arrays, ArraysInstanced, Elements, ElementsBaseVertex, ElementsInstanced
};
struct CmdMeta {
    std::string name;
    std::uint16_t id = 0;
    Op op = Op::Other;
    DrawKind draw_kind = DrawKind::Other;
    bool is_draw = false;
    bool is_dispatch = false;
    bool is_state_bind = false;
};
std::vector<CmdMeta> g_cmd_metas;
std::unordered_map<std::string, std::uint16_t> g_cmd_meta_by_name;
std::vector<std::uint64_t> g_recorded_counts, g_submitted_counts;

const CmdMeta& cmd_meta_of(const std::string& name) {
    if (const auto it = g_cmd_meta_by_name.find(name); it != g_cmd_meta_by_name.end())
        return g_cmd_metas[it->second];
    const std::uint16_t id = static_cast<std::uint16_t>(g_cmd_metas.size());
    const std::string_view n = name.size() > 16 ? std::string_view(name).substr(16) : std::string_view(name);
    Op op = Op::Other;
    DrawKind dk = DrawKind::Other;
    static constexpr std::pair<std::string_view, Op> kTable[] = {
        {"SetRenderTargets", Op::SetRenderTargets}, {"SetViewport", Op::SetViewport}, {"SetViewports", Op::SetViewports},
        {"SetScissor", Op::SetScissor}, {"SetScissors", Op::SetScissors}, {"ClearColor", Op::ClearColor},
        {"ClearColori", Op::ClearColor}, {"ClearColorui", Op::ClearColor}, {"ClearDepthStencil", Op::ClearDepthStencil},
        {"CopyBufferToTexture", Op::CopyBufferToTexture}, {"CopyTextureToBuffer", Op::CopyTextureToBuffer},
        {"CopyTextureToTexture", Op::CopyTextureToTexture}, {"SetCopyRowStride", Op::SetCopyRowStride},
        {"SetCopyImageStride", Op::SetCopyImageStride}, {"SetTexturePool", Op::SetTexturePool}, {"SetSamplerPool", Op::SetSamplerPool},
        {"BindTexture", Op::BindTexture}, {"BindTextures", Op::BindTextures}, {"BindProgram", Op::BindProgram},
        {"BindUniformBuffer", Op::BindUniformBuffer}, {"BindStorageBuffer", Op::BindStorageBuffer},
        {"UpdateUniformBuffer", Op::UpdateUniformBuffer},
        {"BindVertexBuffer", Op::BindVertexBuffer}, {"BindVertexBuffers", Op::BindVertexBuffers},
        {"BindVertexAttribState", Op::BindVertexAttribState}, {"BindVertexStreamState", Op::BindVertexStreamState},
        {"BindBlendState", Op::BindBlendState}, {"BindColorState", Op::BindColorState},
        {"BindChannelMaskState", Op::BindChannelMaskState}, {"BindDepthStencilState", Op::BindDepthStencilState},
        {"BindPolygonState", Op::BindPolygonState}, {"SetPolygonOffsetClamp", Op::SetPolygonOffsetClamp},
        {"SetBlendColor", Op::SetBlendColor},
        {"SetStencilValueMask", Op::SetStencilValueMask}, {"SetStencilMask", Op::SetStencilMask},
        {"SetStencilRef", Op::SetStencilRef}, {"ResetCounter", Op::ResetCounter}, {"ReportCounter", Op::ReportCounter},
        {"FenceSync", Op::FenceSync}, {"Barrier", Op::Barrier}, {"CallCommands", Op::CallCommands}, {"CopyCommands", Op::CallCommands}
    };
    for (const auto& [k, v] : kTable) {
        if (n == k) {
            op = v;
            break;
        }
    }
    const bool is_draw = (n.rfind("Draw", 0) == 0);
    if (is_draw) {
        op = Op::Draw;
        if (n == "DrawArrays") dk = DrawKind::Arrays;
        else if (n == "DrawArraysInstanced") dk = DrawKind::ArraysInstanced;
        else if (n == "DrawElements") dk = DrawKind::Elements;
        else if (n == "DrawElementsBaseVertex") dk = DrawKind::ElementsBaseVertex;
        else if (n == "DrawElementsInstanced") dk = DrawKind::ElementsInstanced;
    }
    const bool is_dispatch = (n.rfind("Dispatch", 0) == 0);
    const bool is_state_bind = (op != Op::BindVertexAttribState && op != Op::BindVertexStreamState &&
                                name.find("State") != std::string::npos);
    g_cmd_metas.push_back({name, id, op, dk, is_draw, is_dispatch, is_state_bind});
    g_cmd_meta_by_name.emplace(name, id);
    g_recorded_counts.resize(g_cmd_metas.size(), 0);
    g_submitted_counts.resize(g_cmd_metas.size(), 0);
    return g_cmd_metas[id];
}

void window_builder_defaults(GuestContext& c, GuestMemory&) { g_window_builders[c.x[0]] = {}; }
void window_builder_native(GuestContext& c, GuestMemory&) { g_window_builders[c.x[0]].native = c.x[1]; }
void window_builder_textures(GuestContext& c, GuestMemory& m) {  // (builder, int count, NVNtexture* const* textures)
    auto& b = g_window_builders[c.x[0]];
    const std::uint32_t n = static_cast<std::uint32_t>(c.x[1]);
    if (n > 8 || !m.contains(c.x[2], n * 8ull)) fail(c, "window texture list out of range");
    b.textures.clear();
    for (std::uint32_t i = 0; i < n; ++i) b.textures.push_back(m.read<std::uint64_t>(c.x[2] + i * 8));
}
void window_builder_interval(GuestContext& c, GuestMemory&) { g_window_builders[c.x[0]].interval = static_cast<std::uint32_t>(c.x[1]); }
void window_initialize(GuestContext& c, GuestMemory&) {  // NVNboolean (window, builder)
    const WindowBuilder& b = g_window_builders[c.x[1]];
    if (b.textures.empty()) fail(c, "window without textures");
    for (GuestAddr tex : b.textures) {
        Texture& wt = texture_of(c, tex);
        wt.is_window_tex = true;
        ensure_image(c, wt);
    }
    const Texture& first = texture_of(c, b.textures[0]);
    std::unique_ptr<vk::PresentTarget> target;
    std::string error;
    if (auto factory = vk::get_present_target_factory()) {
        target = factory(context(), first.desc.width, first.desc.height, error);
        if (!target) {
            log("nvn: VR present target failed (%s); falling back to desktop window", error.c_str());
            error.clear();
        }
    }
    if (!target) {
        auto desktop = std::make_unique<vk::DesktopWindow>();
        if (!desktop->create(context(), first.desc.width, first.desc.height, error)) fail(c, "desktop window: " + error);
        target = std::move(desktop);
    }
    target->set_present_interval(b.interval);
    target->set_wait_unlock_mutex(&nvn::nvn_mutex());
    Window w{b.textures, std::vector<std::uint64_t>(b.textures.size(), 0), b.interval, 0, 0, {}, false, std::move(target)};
    g_windows[c.x[0]] = std::move(w);
    if (!g_primary_window) {
        g_primary_window = c.x[0];
        g_primary_win_log_w = first.desc.width;
        g_primary_win_log_h = first.desc.height;
        g_primary_crop_log_w = first.desc.width;
        g_primary_crop_log_h = first.desc.height;
    }
    log("nvn: window %ux%u (vk %ux%u) with %zu textures", first.desc.width, first.desc.height, first.vk_width, first.vk_height,
        b.textures.size());
    c.x[0] = 1;
}
Window& window_of(GuestContext& c, GuestAddr w) {
    auto it = g_windows.find(w);
    if (it == g_windows.end()) fail(c, "unknown window");
    return it->second;
}
void window_set_crop(GuestContext& c, GuestMemory&) {  // (window, int x, int y, int w, int h)
    Window& w = window_of(c, c.x[0]);
    for (int i = 0; i < 4; ++i) w.crop[i] = static_cast<std::int32_t>(c.x[1 + i]);
    w.has_crop = w.crop[2] > 0 && w.crop[3] > 0;
    if (c.x[0] == g_primary_window) {
        g_primary_crop_log_w = w.has_crop ? static_cast<std::uint32_t>(w.crop[2]) : g_primary_win_log_w;
        g_primary_crop_log_h = w.has_crop ? static_cast<std::uint32_t>(w.crop[3]) : g_primary_win_log_h;
    }
}
void window_get_crop(GuestContext& c, GuestMemory& m) {  // (const NVNwindow*, NVNrectangle*)
    const Window& w = window_of(c, c.x[0]);
    if (!m.contains(c.x[1], 16)) return;
    std::int32_t r[4]{0, 0, 0, 0};
    if (w.has_crop) {
        std::memcpy(r, w.crop, sizeof r);
    } else if (!w.textures.empty()) {
        const Texture& first = texture_of(c, w.textures[0]);
        r[2] = static_cast<std::int32_t>(first.desc.width);
        r[3] = static_cast<std::int32_t>(first.desc.height);
    }
    for (int i = 0; i < 4; ++i) m.write<std::int32_t>(c.x[1] + i * 4, r[i]);
}
void window_set_interval(GuestContext& c, GuestMemory&) {
    Window& w = window_of(c, c.x[0]);
    w.interval = static_cast<std::uint32_t>(c.x[1]);
    if (w.target) w.target->set_present_interval(w.interval);
}
void window_get_interval(GuestContext& c, GuestMemory&) { c.x[0] = window_of(c, c.x[0]).interval; }

// ---- sync: real per-submit GPU fence tracking across kFramesInFlight ring slots
struct SyncObj {
    bool signaled = false;
    std::uint64_t submit_serial = 0;
};
std::uint64_t g_submit_serial = 0;
std::unordered_map<GuestAddr, SyncObj> g_syncs;
constexpr std::uint32_t kSyncAlreadySignaled = 0, kSyncConditionSatisfied = 1, kSyncTimeoutExpired = 2;
std::uint32_t wait_for_serial(GuestMemory* m, std::uint64_t target_serial, std::uint64_t timeout_ns);
void sync_initialize(GuestContext& c, GuestMemory&) { g_syncs[c.x[0]] = {}; c.x[0] = 1; }
void sync_finalize(GuestContext& c, GuestMemory&) { g_syncs.erase(c.x[0]); }
void queue_fence_sync(GuestContext& c, GuestMemory&) { g_syncs[c.x[1]] = {true, g_submit_serial}; }  // (queue, sync, condition, flags)
void sync_wait(GuestContext& c, GuestMemory& m) {
    const auto it = g_syncs.find(c.x[0]);
    if (it == g_syncs.end() || !it->second.signaled) {
        c.x[0] = kSyncTimeoutExpired;
        return;
    }
    c.x[0] = wait_for_serial(&m, it->second.submit_serial, c.x[1]);
}

// window acquire: NVNwindowAcquireTextureResult (window, sync, int* index) / queue: (queue, window, int* index)
void acquire(GuestContext& c, GuestMemory& m, GuestAddr window, GuestAddr out_index, GuestAddr sync) {
    Window& w = window_of(c, window);
    if (!m.contains(out_index, 4)) fail(c, "acquire with a bad index pointer");
    const std::uint32_t idx = w.next;
    w.current_acquired = idx;
    m.write<std::int32_t>(out_index, static_cast<std::int32_t>(idx));
    w.next = (w.next + 1) % static_cast<std::uint32_t>(w.textures.size());
    if (sync) {
        const std::uint64_t ps = idx < w.last_present_serial.size() ? w.last_present_serial[idx] : 0;
        g_syncs[sync] = {true, ps};
    }
    c.x[0] = 0;  // success
}
void window_acquire_texture(GuestContext& c, GuestMemory& m) { acquire(c, m, c.x[0], c.x[2], c.x[1]); }
void queue_acquire_texture(GuestContext& c, GuestMemory& m) { acquire(c, m, c.x[1], c.x[2], 0); }
void dump_frame(const Texture& t, VkRect2D crop, std::uint64_t n);
std::uint64_t g_finalized_handles = 0;
std::uint64_t g_prof_rec_ns = 0, g_prof_gpu_ns = 0, g_prof_submits = 0;
void log_nvn_slow_op(const char* op, double ms, double wait_ms, double rec_ms) {
    static std::atomic<int> count{0};
    if (!g_nvn_profile || ms <= 5.0) return;
    if (count.fetch_add(1, std::memory_order_relaxed) >= 16) return;
    if (wait_ms >= 0.0) {
        log("nvn slow %s (#%llu): total=%.2fms wait=%.2fms rec=%.2fms", op,
            static_cast<unsigned long long>(nvn::stats().presents.load()), ms, wait_ms, rec_ms);
    } else {
        log("nvn slow %s (#%llu): %.2fms", op,
            static_cast<unsigned long long>(nvn::stats().presents.load()), ms);
    }
}
void perf_on_present(std::uint64_t n, std::uint64_t present_call_ns);
void profile_on_present(std::uint64_t n);
void maybe_flush_pipeline_cache();
bool blit_supported(VkFormat f, VkFormatFeatureFlags need);
VkImageView ensure_sampled_view(GuestContext& c, Texture& t, shader::TexDim dim, const nvn::TextureViewData* view);
Texture g_vr_hud_tex{};
VkImageView g_vr_hud_view = VK_NULL_HANDLE;       // RGBA8_UNORM (sampling & UNORM UI draws)
VkImageView g_vr_hud_srgb_view = VK_NULL_HANDLE;  // RGBA8_SRGB (color attachment for SRGB UI draws)
bool g_vr_hud_cleared = false;
bool g_vr_hud_has_draws = false;
bool g_vr_hud_from_window_tex = false;
std::atomic<int> g_present_in_flight{0};
struct ScopedPresentInFlight {
    ScopedPresentInFlight() { g_present_in_flight.fetch_add(1, std::memory_order_acq_rel); }
    ~ScopedPresentInFlight() { g_present_in_flight.fetch_sub(1, std::memory_order_acq_rel); }
};
// void nvnQueuePresentTexture(queue, window, int index)
void queue_present_texture(GuestContext& c, GuestMemory&) {
    Window& w = window_of(c, c.x[1]);
    const std::uint32_t index = static_cast<std::uint32_t>(c.x[2]);
    if (index >= w.textures.size()) fail(c, "present of an invalid window texture index");
    Texture& t = texture_of(c, w.textures[index]);
    ensure_image(c, t);
    const std::int32_t tw = static_cast<std::int32_t>(t.desc.width), th = static_cast<std::int32_t>(t.desc.height);
    VkRect2D crop{{0, 0}, {t.desc.width, t.desc.height}};
    if (w.has_crop) {
        const std::int32_t x0 = std::clamp(w.crop[0], 0, tw);
        const std::int32_t x1 = std::clamp(w.crop[0] + w.crop[2], 0, tw);
        const std::int32_t raw_y = g_window_origin_mode == 0 ? (th - (w.crop[1] + w.crop[3])) : w.crop[1];
        const std::int32_t y0 = std::clamp(raw_y, 0, th);
        const std::int32_t y1 = std::clamp(raw_y + w.crop[3], 0, th);
        if (x1 > x0 && y1 > y0) crop = {{x0, y0}, {static_cast<std::uint32_t>(x1 - x0), static_cast<std::uint32_t>(y1 - y0)}};
    }
    const auto phys_sr = nvn::scale_region_2d(crop.offset.x, crop.offset.y, static_cast<std::int32_t>(crop.extent.width),
                                              static_cast<std::int32_t>(crop.extent.height), t.desc.width, t.desc.height,
                                              t.vk_width, t.vk_height);
    const VkRect2D phys_crop{
        {phys_sr.x0, phys_sr.y0},
        {static_cast<std::uint32_t>(std::max<std::int32_t>(1, phys_sr.x1 - phys_sr.x0)),
         static_cast<std::uint32_t>(std::max<std::int32_t>(1, phys_sr.y1 - phys_sr.y0))}};
    const std::uint64_t n = ++nvn::stats().presents;
    if (n == 1 || n % 300 == 0) nvn::log_stats(n == 1 ? "first present" : "present");
    if (g_nvn_profile) profile_on_present(n);
    static const std::vector<std::uint64_t> dump_frames = [] {
        std::vector<std::uint64_t> out;
        if (const char* v = std::getenv("ARMSVR_NVN_DUMP_FRAME")) {
            const char* p = v;
            while (*p) {
                while (*p == ',' || *p == ' ' || *p == ';') ++p;
                if (!*p) break;
                char* end = nullptr;
                const std::uint64_t f = std::strtoull(p, &end, 10);
                if (end == p) break;
                if (f) out.push_back(f);
                p = end;
            }
        }
        return out;
    }();
    if (std::find(dump_frames.begin(), dump_frames.end(), n) != dump_frames.end()) dump_frame(t, phys_crop, n);
    if (n == 300 || n % 3000 == 0) {  // commands submitted vs recorded since the previous report, most frequent first
        for (auto* counts : {&g_submitted_counts, &g_recorded_counts}) {
            std::vector<std::pair<std::uint64_t, std::uint16_t>> v;
            for (std::size_t i = 0; i < counts->size() && i < g_cmd_metas.size(); ++i) {
                if ((*counts)[i]) {
                    v.emplace_back((*counts)[i], static_cast<std::uint16_t>(i));
                    (*counts)[i] = 0;
                }
            }
            std::sort(v.rbegin(), v.rend());
            std::string line;
            for (std::size_t i = 0; i < v.size() && i < 80; ++i)
                line += " " + g_cmd_metas[v[i].second].name.substr(16) + "=" + std::to_string(v[i].first);
            log("nvn: frames up to #%llu, %s:%s", static_cast<unsigned long long>(n),
                counts == &g_submitted_counts ? "submitted" : "recorded", line.c_str());
        }
        log("nvn: %llu command handles finalized by the game so far, %llu lists recorded, %llu submitted", static_cast<unsigned long long>(g_finalized_handles),
            static_cast<unsigned long long>(nvn::stats().lists.load()), static_cast<unsigned long long>(nvn::stats().submits.load()));
    }
    if (index < w.last_present_serial.size()) w.last_present_serial[index] = g_submit_serial;
    VkImageView src_view = VK_NULL_HANDLE;
    if (t.desc.target == kTarget2D) {
        nvn::TextureViewData unorm_view{};
        const nvn::TextureViewData* pv = nullptr;
        std::uint32_t unorm_fmt = t.desc.format;
        if (t.desc.format == 0x38) unorm_fmt = 0x25;       // RGBA8_SRGB -> RGBA8_UNORM
        else if (t.desc.format == 0x37) unorm_fmt = 0x9D;  // RGBX8_SRGB -> RGBX8_UNORM
        else if (t.desc.format == 0x9B) unorm_fmt = 0x99;  // BGRX8_SRGB -> BGRX8_UNORM
        else if (t.desc.format == 0x9C) unorm_fmt = 0x9A;  // BGRA8_SRGB -> BGRA8_UNORM
        if (unorm_fmt != t.desc.format) {
            unorm_view.mask = 4u;
            unorm_view.format = unorm_fmt;
            pv = &unorm_view;
        }
        const VkFormat vf = vk_format(unorm_fmt);
        if (vf != VK_FORMAT_UNDEFINED && !is_depth_stencil(vf) &&
            blit_supported(vf, VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)) {
            src_view = ensure_sampled_view(c, t, shader::TexDim::Tex2D, pv);
        }
    }
    const auto present_t0 = std::chrono::steady_clock::now();
    bool present_ok = false;
    {
        ScopedPresentInFlight pguard;
        present_ok = w.target->present(t.image, {t.vk_width, t.vk_height}, phys_crop, t.layout, src_view);
    }
    const std::uint64_t present_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - present_t0).count());
    if (!present_ok) throw GuestStop{"window closed by the user", c.pc};
    perf_on_present(n, present_ns);
    if (w.target->is_vr_target() && g_vr_hud_has_draws && g_vr_hud_tex.image && g_vr_hud_view) {
        VkRect2D hud_crop{{0, 0}, {g_vr_hud_tex.vk_width, g_vr_hud_tex.vk_height}};
        if (g_vr_hud_from_window_tex) {
            const std::int32_t hw = static_cast<std::int32_t>(g_vr_hud_tex.vk_width);
            const std::int32_t hh = static_cast<std::int32_t>(g_vr_hud_tex.vk_height);
            const std::int32_t hx = std::clamp(phys_crop.offset.x, 0, hw);
            const std::int32_t hy = std::clamp(phys_crop.offset.y, 0, hh);
            const std::uint32_t hcw = static_cast<std::uint32_t>(
                std::clamp<std::int32_t>(static_cast<std::int32_t>(phys_crop.extent.width), 1, std::max(1, hw - hx)));
            const std::uint32_t hch = static_cast<std::uint32_t>(
                std::clamp<std::int32_t>(static_cast<std::int32_t>(phys_crop.extent.height), 1, std::max(1, hh - hy)));
            hud_crop = {{hx, hy}, {hcw, hch}};
        }
        {
            ScopedPresentInFlight pguard;
            (void)w.target->capture_vr_hud(g_vr_hud_tex.image, {g_vr_hud_tex.vk_width, g_vr_hud_tex.vk_height}, hud_crop,
                                           g_vr_hud_tex.layout, g_vr_hud_view);
        }
        g_vr_hud_has_draws = false;
        g_vr_hud_cleared = false;
        g_vr_hud_from_window_tex = false;
    }
    maybe_flush_pipeline_cache();
}

// ---- command buffers -----------------------------------------------------------------------------------
// Every command the game records (state binds, clears, draws, copies...) is kept on the host as a Command: the
// proc name, its integer/float arguments and, for state binds, a snapshot of the state object. EndRecording
// returns a handle naming the finished list; QueueSubmitCommands counts the lists it is given. Nothing is
// translated to Vulkan yet: the lists are what the translator will replay.
struct Command {
    Op op = Op::Other;
    DrawKind draw_kind = DrawKind::Other;
    std::uint16_t name_id = 0;
    std::uint8_t vr_layer_kind = 0;  // 0 = unspecified, 1 = 3D GfxLayer, 2 = 2D UI Layer
    std::uint64_t x[7];  // integer arguments after the command buffer
    std::uint64_t v[3];  // low 64 bits of V0/V1/V2 (float arguments)
    std::shared_ptr<const nvn::StateSnapshot> state;
    std::vector<nvn::ParsedVertexAttrib> vattribs;
    std::vector<nvn::ParsedVertexStream> vstreams;
    std::vector<std::shared_ptr<Texture>> rts;                   // captured textures (SetRenderTargets: colors + optional depth)
    std::vector<nvn::TextureViewData> rt_views;                  // captured NVNtextureView snapshots for colors
    nvn::TextureViewData depth_view{};                           // captured NVNtextureView snapshot for depth
    std::vector<std::uint64_t> extra;  // what pointer arguments pointed to at record time (the game reuses that memory)
    std::vector<std::uint8_t> bytes;   // raw byte payload (UpdateUniformBuffer)
};
struct CmdList { std::vector<Command> cmds; std::uint64_t draws = 0, dispatches = 0; };
struct CommandBuffer { bool recording = false; std::uint64_t command_mem = 0, control_mem = 0; GuestAddr ctrl_ptr = 0; CmdList list; std::size_t used = 0; };  // used: commands of the last list (the game asks after EndRecording)
std::unordered_map<GuestAddr, CommandBuffer> g_cmdbufs;
enum class ListTier : std::uint8_t { Baked = 0, TransientTop = 1, TransientSub = 2 };
struct StoredList {
    std::shared_ptr<CmdList> list;
    std::list<std::uint64_t>::iterator lru_it;
    std::uint64_t created_submit = 0;
    std::uint64_t last_used_submit = 0;
    std::uint32_t use_count = 0;
    ListTier tier = ListTier::Baked;
    GuestAddr ctrl_ptr = 0;
};
std::unordered_map<std::uint64_t, StoredList> g_lists;  // NVNcommandHandle -> recorded list + lifetime state
std::unordered_map<GuestAddr, std::vector<std::uint64_t>> g_lists_by_ctrl;
std::list<std::uint64_t> g_baked_lru;                   // uncalled yet or reused across submits
std::list<std::uint64_t> g_transient_top_lru;           // single-use per-frame top-level lists (32 submits)
std::list<std::uint64_t> g_transient_sub_lru;           // single-use CallCommands sub-lists (evicted first under kMaxLists)
constexpr std::size_t kMaxLists = 262144;               // hard cap if guest never finalizes reused handles
std::uint64_t g_next_handle = 1;

std::list<std::uint64_t>& lru_for(ListTier t) {
    return t == ListTier::TransientTop ? g_transient_top_lru
         : t == ListTier::TransientSub ? g_transient_sub_lru
                                       : g_baked_lru;
}

void erase_stored_list(std::uint64_t handle) {
    const auto it = g_lists.find(handle);
    if (it == g_lists.end()) return;
    const GuestAddr cp = it->second.ctrl_ptr;
    if (cp) {
        if (const auto cit = g_lists_by_ctrl.find(cp); cit != g_lists_by_ctrl.end()) {
            auto& v = cit->second;
            v.erase(std::remove(v.begin(), v.end(), handle), v.end());
            if (v.empty()) g_lists_by_ctrl.erase(cit);
        }
    }
    lru_for(it->second.tier).erase(it->second.lru_it);
    g_lists.erase(it);
}

std::shared_ptr<CmdList> mark_list_used(std::uint64_t handle, bool top_level) {
    const auto it = g_lists.find(handle);
    if (it == g_lists.end()) return nullptr;
    StoredList& sl = it->second;
    if (sl.last_used_submit != g_submit_serial) {
        ++sl.use_count;
        sl.last_used_submit = g_submit_serial;
        ListTier want_tier = ListTier::Baked;
        if (sl.use_count == 1 && (g_submit_serial - sl.created_submit <= 8))
            want_tier = top_level ? ListTier::TransientTop : ListTier::TransientSub;
        lru_for(sl.tier).erase(sl.lru_it);
        sl.tier = want_tier;
        auto& new_lru = lru_for(want_tier);
        new_lru.push_back(handle);
        sl.lru_it = std::prev(new_lru.end());
    }
    return sl.list;
}
void cmdbuf_initialize(GuestContext& c, GuestMemory&) { g_cmdbufs[c.x[0]] = {}; c.x[0] = 1; }
void cmdbuf_finalize(GuestContext& c, GuestMemory&) { g_cmdbufs.erase(c.x[0]); }
void cmdbuf_add_command_memory(GuestContext& c, GuestMemory&) { g_cmdbufs[c.x[0]].command_mem += c.x[3]; }  // (cb, pool, offset, size)
void cmdbuf_add_control_memory(GuestContext& c, GuestMemory&) {  // (cb, void*, size)
    CommandBuffer& cb = g_cmdbufs[c.x[0]];
    cb.control_mem += c.x[2];
    const GuestAddr ptr = c.x[1];
    if (ptr) {
        if (const auto cit = g_lists_by_ctrl.find(ptr); cit != g_lists_by_ctrl.end()) {
            std::vector<std::uint64_t> stale;
            for (const std::uint64_t h : cit->second) {
                const auto lit = g_lists.find(h);
                if (lit != g_lists.end() && lit->second.created_submit < g_submit_serial) stale.push_back(h);
            }
            for (const std::uint64_t h : stale) erase_stored_list(h);
        }
        if (!cb.recording) cb.ctrl_ptr = ptr;
    }
}
void cmdbuf_command_size(GuestContext& c, GuestMemory&) { c.x[0] = g_cmdbufs[c.x[0]].command_mem; }
void cmdbuf_control_size(GuestContext& c, GuestMemory&) { c.x[0] = g_cmdbufs[c.x[0]].control_mem; }
// The game submits a list only if one of these is non-zero (a recorded-but-"empty" list is dropped): report memory
// in proportion to what was recorded since BeginRecording. shortcut: 16 bytes of command memory and 8 of control per command.
void cmdbuf_command_used(GuestContext& c, GuestMemory&) {
    c.x[0] = g_cmdbufs[c.x[0]].used * 16;
}
void cmdbuf_control_used(GuestContext& c, GuestMemory&) { c.x[0] = g_cmdbufs[c.x[0]].used * 8; }
void cmdbuf_command_free(GuestContext& c, GuestMemory&) { c.x[0] = g_cmdbufs[c.x[0]].command_mem; }  // nothing is consumed
void cmdbuf_control_free(GuestContext& c, GuestMemory&) { c.x[0] = g_cmdbufs[c.x[0]].control_mem; }
void cmdbuf_begin(GuestContext& c, GuestMemory&) {
    CommandBuffer& cb = g_cmdbufs[c.x[0]];
    cb.recording = true;
    cb.list = {};
    cb.list.cmds.reserve(64);
    cb.used = 0;
}
void cmdbuf_end(GuestContext& c, GuestMemory&) {
    CommandBuffer& cb = g_cmdbufs[c.x[0]];
    cb.recording = false;
    cb.used = cb.list.cmds.size();
    const std::uint64_t handle = g_next_handle++;  // NVNcommandHandle
    g_baked_lru.push_back(handle);
    g_lists.emplace(handle, StoredList{std::make_shared<CmdList>(std::move(cb.list)), std::prev(g_baked_lru.end()),
                                       g_submit_serial, 0, 0, ListTier::Baked, cb.ctrl_ptr});
    if (cb.ctrl_ptr) g_lists_by_ctrl[cb.ctrl_ptr].push_back(handle);
    cb.list = {};
    ++nvn::stats().lists;
    while (g_lists.size() > kMaxLists) {
        const std::uint64_t vh = !g_transient_top_lru.empty() ? g_transient_top_lru.front()
                               : !g_transient_sub_lru.empty() ? g_transient_sub_lru.front()
                                                              : g_baked_lru.front();
        erase_stored_list(vh);
    }
    c.x[0] = handle;
}
// Shared handler of every other nvnCommandBuffer* proc.
// Copies `n` 64-bit words from a guest pointer argument into the command (zeros if the pointer is bad).
void capture(GuestMemory& m, Command& cmd, GuestAddr p, std::size_t words) {
    for (std::size_t i = 0; i < words; ++i) cmd.extra.push_back(m.contains(p + i * 8, 8) ? m.read<std::uint64_t>(p + i * 8) : 0);
}
void cmdbuf_record(GuestContext& c, GuestMemory& m, const std::string& name) {
    const CmdMeta& meta = cmd_meta_of(name);
    CommandBuffer& cb = g_cmdbufs[c.x[0]];
    Command cmd{meta.op, meta.draw_kind, meta.id, g_vr_layer_record_kind, {c.x[1], c.x[2], c.x[3], c.x[4], c.x[5], c.x[6], c.x[7]}, {c.v[0].lo, c.v[1].lo, c.v[2].lo}, nullptr, {}, {}, {}, {}, {}, {}, {}};
    if (meta.op == Op::BindVertexAttribState) {
        const std::uint64_t n = std::min<std::uint64_t>(c.x[1], 32);
        cmd.vattribs.reserve(n);
        for (std::uint64_t i = 0; i < n; ++i) cmd.vattribs.push_back(nvn::snapshot_vertex_attrib(c.x[2] + i * 4));
    } else if (meta.op == Op::BindVertexStreamState) {
        const std::uint64_t n = std::min<std::uint64_t>(c.x[1], 16);
        cmd.vstreams.reserve(n);
        for (std::uint64_t i = 0; i < n; ++i) cmd.vstreams.push_back(nvn::snapshot_vertex_stream(c.x[2] + i * 8));
    } else if (meta.is_state_bind) {
        cmd.state = nvn::snapshot_state(c.x[1]);
    }
    if (meta.op == Op::CallCommands) {
        capture(m, cmd, c.x[2], std::min<std::uint64_t>(c.x[1], 4096));  // (count, const NVNcommandHandle*)
    } else if (meta.op == Op::BindTextures && static_cast<std::int32_t>(c.x[3]) > 0) {
        capture(m, cmd, c.x[4], std::min<std::uint64_t>(static_cast<std::uint32_t>(c.x[3]), 32));
    } else if (meta.op == Op::SetRenderTargets) {
        const std::uint64_t n = std::min<std::uint64_t>(c.x[1], 8);
        capture(m, cmd, c.x[2], n);  // (n, NVNtexture* const*, views, depth, view)
        cmd.rts.reserve(n + 1);
        for (const GuestAddr ta : cmd.extra) cmd.rts.push_back(find_texture(m, ta));
        cmd.rts.push_back(find_texture(m, c.x[4]));
        cmd.rt_views.reserve(n);
        for (std::uint64_t i = 0; i < n; ++i) {
            const GuestAddr va = (c.x[3] && m.contains(c.x[3] + i * 8, 8)) ? m.read<GuestAddr>(c.x[3] + i * 8) : 0;
            cmd.rt_views.push_back(va ? nvn::snapshot_texture_view(m, va) : nvn::TextureViewData{});
        }
        cmd.depth_view = c.x[5] ? nvn::snapshot_texture_view(m, c.x[5]) : nvn::TextureViewData{};
    } else if (meta.op == Op::ClearColor) {
        capture(m, cmd, c.x[2], 2);  // (index, const T[4], mask)
    } else if (meta.op == Op::SetBlendColor) {
        capture(m, cmd, c.x[1], 2);  // (const float[4])
    } else if (meta.op == Op::BindVertexBuffers) {
        capture(m, cmd, c.x[3], std::min<std::uint64_t>(c.x[2], 16) * 2);  // (first, count, NVNbufferRange*)
    } else if (meta.op == Op::UpdateUniformBuffer && c.x[4] <= 65536 && c.x[5] >= 0x100000 && m.contains(c.x[5], c.x[4])) {
        const auto* p = m.host(c.x[5]);
        cmd.bytes.assign(p, p + c.x[4]);
    } else if (meta.op == Op::CopyBufferToTexture) {
        capture(m, cmd, c.x[4], 3);  // (src, dst, view, region, flags)
        cmd.rts.push_back(find_texture(m, c.x[2]));
    } else if (meta.op == Op::CopyTextureToBuffer) {
        capture(m, cmd, c.x[3], 3);  // (src, view, region, dstAddr, flags)
        cmd.rts.push_back(find_texture(m, c.x[1]));
        cmd.rt_views.push_back(c.x[2] ? nvn::snapshot_texture_view(m, c.x[2]) : nvn::TextureViewData{});
    } else if (meta.op == Op::CopyTextureToTexture) {
        capture(m, cmd, c.x[3], 3), capture(m, cmd, c.x[6], 3);  // (src, view, region, dst, view, region, flags)
        cmd.rts.push_back(find_texture(m, c.x[1]));
        cmd.rts.push_back(find_texture(m, c.x[4]));
        cmd.rt_views.push_back(c.x[2] ? nvn::snapshot_texture_view(m, c.x[2]) : nvn::TextureViewData{});
        cmd.rt_views.push_back(c.x[5] ? nvn::snapshot_texture_view(m, c.x[5]) : nvn::TextureViewData{});
    } else if (meta.op == Op::SetViewports || meta.op == Op::SetScissors) {
        capture(m, cmd, c.x[3], 2);  // first rectangle only
    }
    nvn::Stats& st = nvn::stats();
    ++st.recorded_commands;
    if (meta.is_draw) ++cb.list.draws, ++st.recorded_draws;
    else if (meta.is_dispatch) ++cb.list.dispatches, ++st.recorded_dispatches;
    ++g_recorded_counts[meta.id];
    cb.list.cmds.push_back(std::move(cmd));
    c.x[0] = 0;
}
void device_finalize_command_handle(GuestContext& c, GuestMemory&) {
    ++g_finalized_handles;
    erase_stored_list(c.x[1]);
}  // (device, handle)
// ---- texture pool slots: (pool, int id, const NVNtexture*, const NVNtextureView* or null)
struct TexSlot {
    GuestAddr texture = 0;
    std::shared_ptr<Texture> tex_ptr;
    nvn::TextureViewData view{};
    VkImageView cached_views[8] = {};  // indexed by shader::TexDim; invalidated when slot is re-registered
};
struct TexPoolTable {
    static constexpr std::uint32_t kFlatLimit = 65536;
    std::vector<TexSlot> flat;
    std::unordered_map<std::uint32_t, TexSlot> extra;
    TexSlot& slot_mut(std::uint32_t id) {
        if (id < kFlatLimit) {
            if (id >= flat.size()) flat.resize(id + 1);
            return flat[id];
        }
        return extra[id];
    }
    TexSlot* find(std::uint32_t id) {
        if (id < flat.size()) return (flat[id].texture || flat[id].tex_ptr) ? &flat[id] : nullptr;
        const auto it = extra.find(id);
        return it == extra.end() ? nullptr : &it->second;
    }
    std::size_t approx_count() const { return flat.size() + extra.size(); }
};
std::unordered_map<GuestAddr, TexPoolTable> g_tex_slots;
void on_tex_pool_changed();
void on_samp_pool_changed();
void invalidate_all_tex_slot_views() {
    for (auto& [_, tbl] : g_tex_slots) {
        for (auto& s : tbl.flat) std::fill(std::begin(s.cached_views), std::end(s.cached_views), VK_NULL_HANDLE);
        for (auto& [__, s] : tbl.extra) std::fill(std::begin(s.cached_views), std::end(s.cached_views), VK_NULL_HANDLE);
    }
    on_tex_pool_changed();
}
void texpool_register(GuestContext& c, GuestMemory& m) {
    if (g_nvn_profile) ++g_perf.f_tex_reg_cnt;
    const std::uint32_t id = static_cast<std::uint32_t>(c.x[1]);
    g_tex_slots[c.x[0]].slot_mut(id) = {
        c.x[2], find_texture(m, c.x[2]), c.x[3] ? nvn::snapshot_texture_view(m, c.x[3]) : nvn::TextureViewData{}, {}};
    on_tex_pool_changed();
}
// ---- texture / sampler descriptor pools: NVNboolean (pool, NVNmemoryPool*, ptrdiff_t offset, int count)
// Descriptors are registered by index later; the shim maps an index to its host texture/sampler then.
struct DescriptorPool { GuestAddr memory_pool = 0; std::uint64_t offset = 0; std::uint32_t count = 0; };
std::unordered_map<GuestAddr, DescriptorPool> g_descriptor_pools;  // texture and sampler pools share the map
void descriptor_pool_initialize(GuestContext& c, GuestMemory&) {
    g_descriptor_pools[c.x[0]] = {c.x[1], c.x[2], static_cast<std::uint32_t>(c.x[3])};
    c.x[0] = 1;
}
void descriptor_pool_finalize(GuestContext& c, GuestMemory&);
void descriptor_pool_memory_pool(GuestContext& c, GuestMemory&) { c.x[0] = g_descriptor_pools[c.x[0]].memory_pool; }
void descriptor_pool_offset(GuestContext& c, GuestMemory&) { c.x[0] = g_descriptor_pools[c.x[0]].offset; }
void descriptor_pool_size(GuestContext& c, GuestMemory&) { c.x[0] = g_descriptor_pools[c.x[0]].count; }

// ---- samplers: full NVN sampler state (integer, float, and dereferenced borderColor); translated to VkSampler at first use.
struct SamplerState {
    std::uint32_t min_filter = 1, mag_filter = 1;  // NVN defaults: LINEAR, LINEAR
    std::uint32_t wrap[3] = {1, 1, 1};             // NVN defaults: REPEAT (1)
    float min_lod = 0.f, max_lod = 1000.f, lod_bias = 0.f, max_aniso = 1.f;
    std::uint32_t compare_mode = 0, compare_func = 2;
    std::uint32_t reduction = 0;
    float border_f[4] = {0.f, 0.f, 0.f, 0.f};
    std::uint32_t border_ui[4] = {0, 0, 0, 0};
    bool border_is_int = false;
    float lod_snap = 0.f;
    auto operator<=>(const SamplerState&) const = default;
};
std::unordered_map<GuestAddr, SamplerState> g_sampler_builders, g_samplers;
std::unordered_map<std::uint32_t, SamplerState> g_sampler_by_id;
std::uint32_t g_next_sampler_id = 1;
struct SamplerSlot {
    bool valid = false;
    SamplerState state{};
    VkSampler vk = VK_NULL_HANDLE;
    std::uint8_t vk_aniso_override = 0;
};
struct SamplerPoolTable {
    static constexpr std::uint32_t kFlatLimit = 4096;
    std::vector<SamplerSlot> flat;
    std::unordered_map<std::uint32_t, SamplerSlot> extra;
    SamplerSlot& slot_mut(std::uint32_t id) {
        if (id < kFlatLimit) {
            if (id >= flat.size()) flat.resize(id + 1);
            return flat[id];
        }
        return extra[id];
    }
    SamplerSlot* find(std::uint32_t id) {
        if (id < flat.size()) return flat[id].valid ? &flat[id] : nullptr;
        const auto it = extra.find(id);
        return (it != extra.end() && it->second.valid) ? &it->second : nullptr;
    }
};
std::unordered_map<GuestAddr, SamplerPoolTable> g_registered_samplers;  // sampler pool -> index
void descriptor_pool_finalize(GuestContext& c, GuestMemory&) {
    g_descriptor_pools.erase(c.x[0]);
    g_tex_slots.erase(c.x[0]);
    g_registered_samplers.erase(c.x[0]);
    on_tex_pool_changed();
    on_samp_pool_changed();
}
const SamplerState* find_sampler(GuestMemory& m, GuestAddr addr) {
    if (!addr) return nullptr;
    if (m.contains(addr, 8)) {
        const std::uint64_t tag = m.read<std::uint64_t>(addr);
        if ((tag >> 32) == 0x4E564E53u)
            if (const auto it = g_sampler_by_id.find(static_cast<std::uint32_t>(tag)); it != g_sampler_by_id.end()) return &it->second;
    }
    if (const auto it = g_samplers.find(addr); it != g_samplers.end()) return &it->second;
    return nullptr;
}
float as_f32(std::uint64_t lo) {
    const std::uint32_t u = static_cast<std::uint32_t>(lo);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
std::uint32_t as_u32_bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
void sampler_set_filter(GuestContext& c, GuestMemory&) {
    auto& s = g_sampler_builders[c.x[0]];
    s.min_filter = static_cast<std::uint32_t>(c.x[1]);
    s.mag_filter = static_cast<std::uint32_t>(c.x[2]);
}
void sampler_set_wrap(GuestContext& c, GuestMemory&) {
    auto& s = g_sampler_builders[c.x[0]];
    s.wrap[0] = static_cast<std::uint32_t>(c.x[1]);
    s.wrap[1] = static_cast<std::uint32_t>(c.x[2]);
    s.wrap[2] = static_cast<std::uint32_t>(c.x[3]);
}
void sampler_set_lod_clamp(GuestContext& c, GuestMemory&) {
    auto& s = g_sampler_builders[c.x[0]];
    s.min_lod = as_f32(c.v[0].lo);
    s.max_lod = as_f32(c.v[1].lo);
}
void sampler_set_lod_bias(GuestContext& c, GuestMemory&) { g_sampler_builders[c.x[0]].lod_bias = as_f32(c.v[0].lo); }
void sampler_set_compare(GuestContext& c, GuestMemory&) {
    auto& s = g_sampler_builders[c.x[0]];
    s.compare_mode = static_cast<std::uint32_t>(c.x[1]);
    s.compare_func = static_cast<std::uint32_t>(c.x[2]);
}
void sampler_set_border_f(GuestContext& c, GuestMemory& m) {
    auto& s = g_sampler_builders[c.x[0]];
    s.border_is_int = false;
    if (c.x[1] && m.contains(c.x[1], 16))
        for (int i = 0; i < 4; ++i) s.border_f[i] = as_f32(m.read<std::uint32_t>(c.x[1] + i * 4));
}
void sampler_set_border_i(GuestContext& c, GuestMemory& m) {
    auto& s = g_sampler_builders[c.x[0]];
    s.border_is_int = true;
    if (c.x[1] && m.contains(c.x[1], 16))
        for (int i = 0; i < 4; ++i) s.border_ui[i] = m.read<std::uint32_t>(c.x[1] + i * 4);
}
void sampler_set_aniso(GuestContext& c, GuestMemory&) { g_sampler_builders[c.x[0]].max_aniso = as_f32(c.v[0].lo); }
void sampler_set_reduction(GuestContext& c, GuestMemory&) { g_sampler_builders[c.x[0]].reduction = static_cast<std::uint32_t>(c.x[1]); }
void sampler_set_lod_snap(GuestContext& c, GuestMemory&) { g_sampler_builders[c.x[0]].lod_snap = as_f32(c.v[0].lo); }
void sampler_builder_defaults(GuestContext& c, GuestMemory&) { g_sampler_builders[c.x[0]] = {}; }
void sampler_initialize(GuestContext& c, GuestMemory& m) {
    const SamplerState st = g_sampler_builders[c.x[1]];
    const std::uint32_t id = g_next_sampler_id++;
    g_sampler_by_id[id] = st;
    g_samplers[c.x[0]] = st;
    if (m.contains(c.x[0], 8)) m.write<std::uint64_t>(c.x[0], 0x4E564E5300000000ull | id);
    c.x[0] = 1;
}
void sampler_finalize(GuestContext& c, GuestMemory&) { g_samplers.erase(c.x[0]); }
// void nvnSamplerPoolRegisterSampler(pool, int id, const NVNsampler*) / ...RegisterSamplerBuilder(pool, id, builder)
void register_sampler(GuestContext& c, GuestMemory& m) {
    const SamplerState* s = find_sampler(m, c.x[2]);
    g_registered_samplers[c.x[0]].slot_mut(static_cast<std::uint32_t>(c.x[1])) = {
        true, s ? *s : SamplerState{}, VK_NULL_HANDLE, 0};
    on_samp_pool_changed();
}
void register_sampler_builder(GuestContext& c, GuestMemory&) {
    g_registered_samplers[c.x[0]].slot_mut(static_cast<std::uint32_t>(c.x[1])) = {
        true, g_sampler_builders[c.x[2]], VK_NULL_HANDLE, 0};
    on_samp_pool_changed();
}
void sampler_query(GuestContext& c, GuestMemory& m, const std::string& name) {
    const bool builder = name.rfind("nvnSamplerBuilder", 0) == 0;
    const std::string rest = name.substr(builder ? 17 : 10);
    const GuestAddr obj = c.x[0];
    const std::uint64_t out[3] = {c.x[1], c.x[2], c.x[3]};
    if (rest == "Compare") {
        const SamplerState def{};
        const SamplerState* a = find_sampler(m, obj);
        const SamplerState* b = find_sampler(m, out[0]);
        c.x[0] = (a ? *a : def) == (b ? *b : def);
        return;
    }
    c.x[0] = 0;
    if (rest.rfind("Get", 0) != 0) return;
    const std::string field = rest.substr(3);
    const SamplerState def{};
    const SamplerState& s = builder ? g_sampler_builders[obj] : *(find_sampler(m, obj) ? find_sampler(m, obj) : &def);
    auto wr32 = [&](GuestAddr p, std::uint32_t v) { if (p && m.contains(p, 4)) m.write<std::uint32_t>(p, v); };
    if (field == "MinMagFilter") wr32(out[0], s.min_filter), wr32(out[1], s.mag_filter), c.x[0] = s.min_filter;
    else if (field == "WrapMode") wr32(out[0], s.wrap[0]), wr32(out[1], s.wrap[1]), wr32(out[2], s.wrap[2]), c.x[0] = s.wrap[0];
    else if (field == "LodClamp") wr32(out[0], as_u32_bits(s.min_lod)), wr32(out[1], as_u32_bits(s.max_lod));
    else if (field == "LodBias") c.v[0].lo = as_u32_bits(s.lod_bias);
    else if (field == "Compare") wr32(out[0], s.compare_mode), wr32(out[1], s.compare_func), c.x[0] = s.compare_mode;
    else if (field == "BorderColor" && out[0] && m.contains(out[0], 16))
        for (int i = 0; i < 4; ++i) m.write<std::uint32_t>(out[0] + i * 4, as_u32_bits(s.border_f[i]));
    else if ((field == "BorderColori" || field == "BorderColorui") && out[0] && m.contains(out[0], 16))
        for (int i = 0; i < 4; ++i) m.write<std::uint32_t>(out[0] + i * 4, s.border_ui[i]);
    else if (field == "MaxAnisotropy") c.v[0].lo = as_u32_bits(s.max_aniso);
    else if (field == "ReductionFilter") c.x[0] = s.reduction;
    else if (field == "LodSnap") c.v[0].lo = as_u32_bits(s.lod_snap);
}

// ---- texel upload: block-linear guest data -> VkImage -----------------------------------------------------
// A texture's texels were baked offline in Maxwell block-linear layout: either handed over as packaged data or
// already sitting in its pool storage (BNTX-style resources are loaded straight into a pool). The first time a
// texture is sampled, every level/layer is de-swizzled into a staging buffer and copied into its VkImage.
// Storage that is all zeros (render targets, textures the GPU fills later) is left alone.
// shortcut: 3D textures and depth formats are not uploaded; later CPU writes to the storage are not seen.
struct HostBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* data = nullptr;
    ~HostBuffer() {
        auto& vc = context();
        if (buffer) vkDestroyBuffer(vc.device, buffer, nullptr);
        if (memory) vkFreeMemory(vc.device, memory, nullptr);
    }
    bool create(std::uint64_t size, VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT) {
        auto& vc = context();
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = size;
        bi.usage = usage;
        if (vkCreateBuffer(vc.device, &bi, nullptr, &buffer) != VK_SUCCESS) return false;
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(vc.device, buffer, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = vc.memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        return ai.memoryTypeIndex != UINT32_MAX && vkAllocateMemory(vc.device, &ai, nullptr, &memory) == VK_SUCCESS &&
               vkBindBufferMemory(vc.device, buffer, memory, 0) == VK_SUCCESS && vkMapMemory(vc.device, memory, 0, size, 0, &data) == VK_SUCCESS;
    }
};

std::optional<GuestAddr> texture_source(const Texture& t) {
    if (t.desc.packaged) return t.desc.packaged;
    if (t.pool_gpu_va) return nvn::gpu_to_guest(t.pool_gpu_va + t.desc.offset);
    const auto p = g_pools.find(t.desc.pool);
    if (p == g_pools.end()) return std::nullopt;
    return nvn::gpu_to_guest(p->second.gpu_va + t.desc.offset);
}

void upload_contents(GuestContext& c, GuestMemory& m, Texture& t) {
    if (t.contents) return;
    const VkFormat fmt = vk_format(t.desc.format);
    if (fmt == VK_FORMAT_UNDEFINED) fail(c, "texture used before its packaged format is decoded");
    if (is_depth_stencil(fmt)) {
        ensure_image(c, t);
        t.contents = true;
        return;
    }
    const auto src = texture_source(t);
    if (!src) {
        ensure_image(c, t);
        return;
    }
    const std::uint32_t block = is_compressed(fmt) ? 4 : 1, bpb = format_bytes(t.desc.format);
    auto has_nonzero = [](const std::uint8_t* p, std::size_t n) {
        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            std::uint64_t w;
            std::memcpy(&w, p + i, 8);
            if (w) return true;
        }
        for (; i < n; ++i)
            if (p[i]) return true;
        return false;
    };
    // Levels/layers of the guest layout come from the descriptor: t.vk_levels / t.vk_layers are only valid once the
    // VkImage exists, and reading them before ensure_image() (1/1 defaults) left mips 1..N and cube faces 1..5 black.
    const bool desc_is1d = t.desc.target == kTarget1D || t.desc.target == kTarget1DArray;
    const bool desc_is3d = t.desc.target == kTarget3D;
    const std::uint32_t desc_levels = nvn::texture_mip_count(t.desc.levels, t.desc.width, desc_is1d ? 1u : t.desc.height,
                                                             desc_is3d ? t.desc.depth : 1u);
    const std::uint32_t desc_layers = nvn::texture_layer_count(t.desc.target, t.desc.depth);

    if (t.desc.stride > 0) {
        if (t.desc.target == kTarget3D || desc_layers > 1) {
            ensure_image(c, t);
            return;
        }
        const std::uint32_t wb = ((std::max(1u, t.desc.width) + block - 1) / block) * bpb;
        const std::uint32_t hb = (std::max(1u, t.desc.height) + block - 1) / block;
        if (!wb || !hb || t.desc.stride < wb) {
            ensure_image(c, t);
            return;
        }
        const std::uint64_t src_bytes = std::uint64_t(hb - 1) * t.desc.stride + wb;
        if (!m.contains(*src, src_bytes)) {
            ensure_image(c, t);
            return;
        }
        if (t.last_zero_probe_submit == g_submit_serial) {
            ensure_image(c, t);
            return;
        }
        const std::uint8_t* s = m.host(*src);
        if (!has_nonzero(s, static_cast<std::size_t>(src_bytes))) {
            t.last_zero_probe_submit = g_submit_serial;
            ensure_image(c, t);
            return;
        }
        t.cpu_uploaded = true;
        if (t.image && t.res_scale_q > 4u && !t.is_window_tex) reset_texture_to_unscaled(t);
        const bool had_image = (t.image != VK_NULL_HANDLE);
        const bool skip_clear = !had_image && desc_levels == 1 && desc_layers == 1;
        ensure_image(c, t, skip_clear);
        t.contents = true;
        const std::uint64_t copy_bytes = std::uint64_t(wb) * hb;
        const std::uint64_t req_align = std::lcm<std::uint64_t>(4u, std::max<std::uint64_t>(1u, bpb));
        VkBuffer st_buf = VK_NULL_HANDLE;
        std::uint64_t st_off = 0;
        void* st_ptr = nullptr;
        HostBuffer fallback_staging;
        const bool async_upload = in_active_queue_submit();
        if (async_upload) {
            if (!alloc_upload_staging(copy_bytes, req_align, st_buf, st_off, st_ptr)) return;
        } else {
            if (!fallback_staging.create(copy_bytes)) return;
            st_buf = fallback_staging.buffer;
            st_off = 0;
            st_ptr = fallback_staging.data;
        }
        for (std::uint32_t y = 0; y < hb; ++y)
            std::memcpy(static_cast<std::uint8_t*>(st_ptr) + std::uint64_t(y) * wb, s + std::uint64_t(y) * t.desc.stride, wb);
        VkBufferImageCopy r{};
        r.bufferOffset = st_off;
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {t.desc.width, t.desc.height, 1};
        if (async_upload) {
            VkCommandBuffer scb = begin_or_get_setup_cb();
            if (!skip_clear) {
                VkMemoryBarrier wb_bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                wb_bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                wb_bar.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                vkCmdPipelineBarrier(scb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &wb_bar, 0,
                                     nullptr, 0, nullptr);
            }
            vkCmdCopyBufferToImage(scb, st_buf, t.image, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
        } else {
            context().one_shot([&](VkCommandBuffer cb) {
                vkCmdCopyBufferToImage(cb, st_buf, t.image, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
            });
        }
        ++nvn::stats().texture_uploads;
        return;
    }

    const std::uint32_t slices_arg = (desc_is3d && desc_levels == 1) ? t.desc.depth : desc_layers;
    const nvn::SurfaceLayout lay = nvn::block_linear_layout(
        {t.desc.width, t.desc.height, slices_arg, desc_levels, bpb, block, t.desc.block_height_log2, t.desc.has_packaged_layout});
    if (!m.contains(*src, lay.total)) {
        ensure_image(c, t);
        return;
    }
    if (t.last_zero_probe_submit == g_submit_serial) {
        ensure_image(c, t);
        return;
    }
    const std::uint8_t* s = m.host(*src);
    if (!has_nonzero(s, static_cast<std::size_t>(lay.total))) {
        t.last_zero_probe_submit = g_submit_serial;
        ensure_image(c, t);
        return;
    }
    const std::uint64_t align = std::lcm<std::uint64_t>(4u, std::max<std::uint64_t>(1u, bpb));
    auto emit_setup_copy = [&](VkBuffer st_buf, bool skipped_clear, const std::vector<VkBufferImageCopy>& regions) {
        if (in_active_queue_submit()) {
            VkCommandBuffer scb = begin_or_get_setup_cb();
            if (!skipped_clear) {
                VkMemoryBarrier wb_bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                wb_bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                wb_bar.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                vkCmdPipelineBarrier(scb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &wb_bar, 0,
                                     nullptr, 0, nullptr);
            }
            vkCmdCopyBufferToImage(scb, st_buf, t.image, VK_IMAGE_LAYOUT_GENERAL, static_cast<std::uint32_t>(regions.size()),
                                   regions.data());
        } else {
            context().one_shot([&](VkCommandBuffer cb) {
                vkCmdCopyBufferToImage(cb, st_buf, t.image, VK_IMAGE_LAYOUT_GENERAL, static_cast<std::uint32_t>(regions.size()),
                                       regions.data());
            });
        }
    };

    if (t.desc.target == kTarget3D) {
        const std::uint32_t plan_levels = static_cast<std::uint32_t>(lay.levels.size());
        std::uint64_t linear_3d = 0, src_need = 0;
        for (std::uint32_t l = 0; l < plan_levels; ++l) {
            const std::uint32_t dl = std::max(1u, t.desc.depth >> l);
            const std::uint64_t lvl_bytes = std::uint64_t(lay.levels[l].width_blocks) * bpb * lay.levels[l].height_blocks * dl;
            linear_3d += (lvl_bytes + align - 1) / align * align;
            const std::uint64_t slice_src = (desc_levels == 1) ? lay.layer_stride : lay.levels[l].size;
            src_need = std::max(src_need, (desc_levels == 1 ? lay.levels[l].offset : src_need) + slice_src * dl);
        }
        if (!m.contains(*src, src_need)) {
            ensure_image(c, t);
            return;
        }
        t.cpu_uploaded = true;
        if (t.image && t.res_scale_q > 4u && !t.is_window_tex) reset_texture_to_unscaled(t);
        const bool had_image = (t.image != VK_NULL_HANDLE);
        const bool skip_clear = !had_image && plan_levels == desc_levels && t.desc.width <= 4096 && t.desc.height <= 4096;
        ensure_image(c, t, skip_clear);
        t.contents = true;
        const std::uint32_t up_levels = std::min<std::uint32_t>(plan_levels, t.vk_levels);
        VkBuffer st_buf = VK_NULL_HANDLE;
        std::uint64_t st_off = 0;
        void* st_ptr = nullptr;
        HostBuffer fallback_staging;
        if (in_active_queue_submit()) {
            if (!alloc_upload_staging(linear_3d, align, st_buf, st_off, st_ptr)) return;
        } else {
            if (!fallback_staging.create(linear_3d)) return;
            st_buf = fallback_staging.buffer;
            st_off = 0;
            st_ptr = fallback_staging.data;
        }
        std::vector<VkBufferImageCopy> regions;
        regions.reserve(up_levels);
        std::uint64_t at = 0, src_base = 0;
        for (std::uint32_t l = 0; l < up_levels; ++l) {
            const nvn::LevelLayout& lv = lay.levels[l];
            const std::uint32_t wb = lv.width_blocks * bpb;
            const std::uint32_t dl = std::max(1u, t.desc.depth >> l);
            const std::uint64_t slice_bytes = std::uint64_t(wb) * lv.height_blocks;
            const std::uint64_t slice_stride = (desc_levels == 1) ? lay.layer_stride : lv.size;
            const std::uint64_t lvl_off = (desc_levels == 1) ? lv.offset : src_base;
            VkBufferImageCopy r{};
            r.bufferOffset = st_off + at;
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l, 0, 1};
            r.imageExtent = {std::max(1u, t.desc.width >> l), std::max(1u, t.desc.height >> l), dl};
            regions.push_back(r);
            for (std::uint32_t z = 0; z < dl; ++z) {
                nvn::deswizzle(s + lvl_off + z * slice_stride, lv.size, static_cast<std::uint8_t*>(st_ptr) + at, wb,
                               lv.height_blocks, lv.block_height);
                at += slice_bytes;
            }
            at = (at + align - 1) / align * align;
            src_base += slice_stride * dl;
        }
        emit_setup_copy(st_buf, skip_clear, regions);
        ++nvn::stats().texture_uploads;
        return;
    }

    t.cpu_uploaded = true;
    if (t.image && t.res_scale_q > 4u && !t.is_window_tex) reset_texture_to_unscaled(t);
    const bool had_image = (t.image != VK_NULL_HANDLE);
    const bool skip_clear = !had_image && static_cast<std::uint32_t>(lay.levels.size()) == desc_levels &&
                            t.desc.width <= 4096 && t.desc.height <= 4096;
    ensure_image(c, t, skip_clear);
    t.contents = true;
    // Upload every level/layer the guest layout holds that the VkImage also has.
    const std::uint32_t up_levels = std::min<std::uint32_t>(static_cast<std::uint32_t>(lay.levels.size()), t.vk_levels);
    const std::uint32_t up_layers = std::min<std::uint32_t>(desc_layers, t.vk_layers);

    std::uint64_t linear = 0;
    for (std::uint32_t l = 0; l < up_levels; ++l)
        linear += (std::uint64_t(lay.levels[l].width_blocks) * bpb * lay.levels[l].height_blocks + align - 1) / align * align;
    VkBuffer st_buf = VK_NULL_HANDLE;
    std::uint64_t st_off = 0;
    void* st_ptr = nullptr;
    HostBuffer fallback_staging;
    if (in_active_queue_submit()) {
        if (!alloc_upload_staging(linear * up_layers, align, st_buf, st_off, st_ptr)) return;
    } else {
        if (!fallback_staging.create(linear * up_layers)) return;
        st_buf = fallback_staging.buffer;
        st_off = 0;
        st_ptr = fallback_staging.data;
    }
    std::vector<VkBufferImageCopy> regions;
    regions.reserve(std::size_t(up_layers) * up_levels);
    std::uint64_t at = 0;
    for (std::uint32_t layer = 0; layer < up_layers; ++layer)
        for (std::uint32_t l = 0; l < up_levels; ++l) {
            const nvn::LevelLayout& lv = lay.levels[l];
            const std::uint32_t wb = lv.width_blocks * bpb;
            nvn::deswizzle(s + layer * lay.layer_stride + lv.offset, lv.size, static_cast<std::uint8_t*>(st_ptr) + at, wb,
                           lv.height_blocks, lv.block_height);
            VkBufferImageCopy r{};
            r.bufferOffset = st_off + at;
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l, layer, 1};
            r.imageExtent = {std::max(1u, t.desc.width >> l), std::max(1u, t.desc.height >> l), 1};
            regions.push_back(r);
            at += (std::uint64_t(wb) * lv.height_blocks + align - 1) / align * align;
        }
    emit_setup_copy(st_buf, skip_clear, regions);
    ++nvn::stats().texture_uploads;
}

// ARMSVR_NVN_DUMP_FRAME=N: the texture presented as frame N is written to frame_N.ppm in the working directory
// (8-bit RGBA formats only), to check the output without looking at the window. The image is game output: keep it local.
void dump_frame(const Texture& t, VkRect2D crop, std::uint64_t n) {
    const VkFormat f = vk_format(t.desc.format);
    if (f != VK_FORMAT_R8G8B8A8_UNORM && f != VK_FORMAT_R8G8B8A8_SRGB) return log("nvn: frame dump: format 0x%x not supported", t.desc.format);
    const std::int32_t tw = static_cast<std::int32_t>(t.vk_width), th = static_cast<std::int32_t>(t.vk_height);
    const std::int32_t x0 = std::clamp(crop.offset.x, 0, tw), y0 = std::clamp(crop.offset.y, 0, th);
    const std::uint32_t w = std::min<std::uint32_t>(crop.extent.width ? crop.extent.width : t.vk_width, static_cast<std::uint32_t>(tw - x0));
    const std::uint32_t h = std::min<std::uint32_t>(crop.extent.height ? crop.extent.height : t.vk_height, static_cast<std::uint32_t>(th - y0));
    if (!w || !h) return;
    HostBuffer b;
    if (!b.create(std::uint64_t(w) * h * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT)) return;
    context().one_shot([&](VkCommandBuffer cb) {
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageOffset = {x0, y0, 0};
        r.imageExtent = {w, h, 1};
        vkCmdCopyImageToBuffer(cb, t.image, VK_IMAGE_LAYOUT_GENERAL, b.buffer, 1, &r);
    });
    const std::string path = "frame_" + std::to_string(n) + ".ppm";
    FILE* out = std::fopen(path.c_str(), "wb");
    if (!out) return;
    std::fprintf(out, "P6 %u %u 255\n", w, h);
    const auto* p = static_cast<const std::uint8_t*>(b.data);
    std::vector<std::uint8_t> row(std::size_t(w) * 3);
    std::uint64_t nonzero = 0;
    for (std::uint32_t y = 0; y < h; ++y) {
        for (std::uint32_t x = 0; x < w; ++x)
            for (int k = 0; k < 3; ++k) nonzero += (row[x * 3 + k] = p[(std::size_t(y) * w + x) * 4 + k]) != 0;
        std::fwrite(row.data(), 1, row.size(), out);
    }
    std::fclose(out);
    log("nvn: frame %llu (%ux%u) written to %s, %llu non-zero channels", static_cast<unsigned long long>(n), w, h, path.c_str(),
        static_cast<unsigned long long>(nonzero));
}

// ---- command execution ------------------------------------------------------------------------------------
// nvnQueueSubmitCommands replays the recorded lists into one Vulkan command buffer, submits it and waits (the
// shim's queue is synchronous: a fence or sync after a submit is already signalled). Executed today: render
// target/viewport/scissor state, clears, buffer->texture and texture->texture copies, barriers. Draws only feed
// the shader report (no shader translation yet). The state carries over from one submit to the next, as on a
// queue.
// ARMSVR_NVN_DEBUG_VIEW=1: a stand-in for the missing shaders, each draw blits the first texture bound to a
// non-vertex stage onto render target 0 over the viewport, so textures and the present path can be checked.
struct ExecState {
    GuestAddr colors[8] = {};
    std::shared_ptr<Texture> color_tex[8], depth_tex;
    nvn::TextureViewData color_views[8]{}, depth_view{};
    std::uint32_t color_count = 0;
    GuestAddr depth = 0;
    float viewport[4] = {};
    std::int32_t scissor[4] = {};
    bool has_viewport = false, has_scissor = false;
    GuestAddr texture_pool = 0, sampler_pool = 0;
    std::uint64_t textures[2][shader::kMaxTexSlots] = {};
    std::uint32_t tex_bound_mask[2] = {};
    std::int64_t row_stride = 0, image_stride = 0;
    GuestAddr program = 0;
    struct BoundBuf { std::uint64_t va = 0, size = 0; };
    BoundBuf ubos[2][18] = {};   // [0=VS, 1=PS][bank]
    BoundBuf ssbos[2][16] = {};  // [0=VS, 1=PS][index]
    BoundBuf vbos[16] = {};
    std::vector<nvn::ParsedVertexAttrib> vertex_attribs;
    std::vector<nvn::ParsedVertexStream> vertex_streams;
    std::shared_ptr<const nvn::StateSnapshot> blend_states[8];
    std::shared_ptr<const nvn::StateSnapshot> color_state, channel_mask_state, depth_stencil_state, polygon_state;
    float blend_color[4] = {0.f, 0.f, 0.f, 0.f};
    float depth_bias_factor = 0.f, depth_bias_units = 0.f, depth_bias_clamp = 0.f;
    std::uint32_t stencil_val_mask[2] = {0xff, 0xff}, stencil_wmask[2] = {0xff, 0xff}, stencil_ref[2] = {0, 0};
    std::uint64_t samples_passed = 0;
    std::unordered_map<GuestAddr, std::uint64_t> updated_pool_vas;
    struct GpuUpdatedRange {
        std::uint64_t start_va = 0;
        std::uint64_t end_va = 0;
        std::uint64_t submit_serial = 0;
    };
    std::vector<GpuUpdatedRange> gpu_updated_ranges;
    static constexpr std::size_t kUboSnapSlots = 4096;
    struct UboSnapEntry {
        std::uint64_t phys_va = 0;
        std::uint64_t range = 0;
        std::uint64_t roff = 0;
        std::uint32_t gen = 0;
    };
    std::array<UboSnapEntry, kUboSnapSlots> ubo_snap_table{};
    std::uint32_t ubo_snap_gen = 1;

    void record_gpu_updated_range(std::uint64_t phys_va, std::uint64_t sz, std::uint64_t serial) {
        if (!sz) return;
        const std::uint64_t end_va = phys_va + sz;
        for (auto& r : gpu_updated_ranges) {
            if (r.start_va == phys_va && r.end_va == end_va) {
                r.submit_serial = serial;
                return;
            }
        }
        gpu_updated_ranges.push_back({phys_va, end_va, serial});
    }

    bool is_phys_va_gpu_updated(std::uint64_t phys_va, std::uint64_t sz) const {
        if (gpu_updated_ranges.empty()) return false;
        const std::uint64_t end_va = phys_va + sz;
        for (const auto& r : gpu_updated_ranges) {
            if (phys_va < r.end_va && end_va > r.start_va) return true;
        }
        return false;
    }

    void reset_ubo_snap_cache() {
        if (++ubo_snap_gen == 0u) {
            for (auto& e : ubo_snap_table) e.gen = 0u;
            ubo_snap_gen = 1u;
        }
    }
    struct PendingReadback {
        std::shared_ptr<HostBuffer> staging;
        GuestAddr dst = 0;
        std::uint64_t bytes = 0;
    };
    struct TempImage {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
    };
    std::vector<PendingReadback> readbacks;
    std::vector<TempImage> temp_images;
    bool in_rendering = false;
    std::uint32_t active_rt_w = 0, active_rt_h = 0, active_color_count = 0;
    Texture* active_color_tex[8] = {};
    VkImageView active_color_views[8] = {};
    Texture* active_depth_tex = nullptr;
    VkImageView active_depth_view = VK_NULL_HANDLE;

    // Hot-path caches across draws / inside a recorded command buffer.
    bool rt_dirty = true;
    Texture* resolved_rts[8] = {};
    VkImageView resolved_rt_views[8] = {};
    VkFormat resolved_color_fmts[8] = {};
    std::uint32_t resolved_color_count = 0;
    Texture* resolved_depth_t = nullptr;
    VkImageView resolved_depth_view = VK_NULL_HANDLE;
    VkFormat resolved_depth_fmt = VK_FORMAT_UNDEFINED;
    std::uint32_t resolved_rt_w = 0, resolved_rt_h = 0;
    std::uint32_t resolved_logical_w = 0, resolved_logical_h = 0;

    bool vertex_layout_dirty = true;
    VkVertexInputBindingDescription base_vbinds[32]{};
    std::uint32_t base_num_vbinds = 0;
    VkVertexInputAttributeDescription base_vattrs[32]{};
    std::uint32_t base_num_vattrs = 0;
    std::uint32_t base_int_inputs = 0, base_sint_inputs = 0, base_uscaled_inputs = 0, base_sscaled_inputs = 0;
    std::uint32_t base_bound_locs = 0, base_used_streams = 0;

    bool pipeline_dirty = true;
    GuestAddr cached_prog_addr = 0;
    std::uint64_t cached_prog_gen = 0;
    const struct ResolvedProgram* cached_prog = nullptr;
    const struct ShaderModuleEntry* cached_vs = nullptr;
    const struct ShaderModuleEntry* cached_ps = nullptr;
    VkPrimitiveTopology cached_topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipeline cached_pipe = VK_NULL_HANDLE;
    std::uint32_t cached_num_vbinds = 0;
    std::int32_t cached_dummy_vbo_slot = -1;
    std::uint8_t cached_frag_coord_scale_q = 4;
    bool cached_vr_hud_alpha = false;

    VkPipeline cb_bound_pipe = VK_NULL_HANDLE;
    std::uint32_t cb_dyn_dirty = 0x7Fu;
    VkViewport cb_last_vp{};
    VkRect2D cb_last_sc{};
    bool cb_has_last_vp = false, cb_has_last_sc = false;

    // Hot-path descriptor / UBO / SSBO / VBO / IBO caches (reset per submit).
    bool cached_tex_pool_valid = false;
    TexPoolTable* cached_tex_pool_tbl = nullptr;
    bool cached_samp_pool_valid = false;
    SamplerPoolTable* cached_samp_pool_tbl = nullptr;

    std::uint32_t ubo_dirty_mask[2] = {0x3FFFFu, 0x3FFFFu};
    VkDescriptorBufferInfo cached_ubo_bi[2][18]{};
    std::uint64_t cached_c1_va[2] = {0, 0};
    std::uint64_t cached_c1_size[2] = {0, 0};
    bool ssbo_dirty[2] = {true, true};
    VkDescriptorBufferInfo cached_bank0_bi[2]{};

    VkDescriptorSet cb_bound_ds = VK_NULL_HANDLE;
    bool cb_ds_dirty = true;
    const struct ResolvedProgram* cb_ds_prog = nullptr;
    std::uint64_t cb_ds_prog_gen = 0;
    std::uint8_t cb_ds_aniso = 0xFFu;
    Texture* cb_ds_sampled_texs[2 * shader::kMaxTexSlots]{};
    std::uint32_t cb_ds_num_sampled = 0;

    std::uint32_t vbo_dirty_mask = 0xFFFFu;
    VkBuffer cb_last_vbufs[32]{};
    VkDeviceSize cb_last_voffs[32]{};
    std::uint32_t cb_last_num_vbinds = 0;
    std::int32_t cb_last_dummy_vbo_slot = -2;
    VkBuffer cb_last_ibuf = VK_NULL_HANDLE;
    VkDeviceSize cb_last_ioff = 0;
    VkIndexType cb_last_itype = VK_INDEX_TYPE_UINT16;

    std::uint64_t submit_cmd_count = 0;
    std::uint64_t submit_draw_count = 0;

    int vr_3d_depth = 0;
    int vr_hud_depth = 0;
} g_exec;

void on_window_origin_changed() { g_exec.cb_dyn_dirty |= 0x3u; }
void on_depth_mode_changed() { g_exec.pipeline_dirty = true; }
void on_pool_table_changed() {
    g_exec.ubo_dirty_mask[0] = g_exec.ubo_dirty_mask[1] = 0x3FFFFu;
    g_exec.ssbo_dirty[0] = g_exec.ssbo_dirty[1] = true;
    g_exec.vbo_dirty_mask = 0xFFFFu;
    g_exec.cb_ds_dirty = true;
    g_exec.cb_last_ibuf = VK_NULL_HANDLE;
}
void on_tex_pool_changed() {
    g_exec.cached_tex_pool_valid = false;
    g_exec.cb_ds_dirty = true;
}
void on_samp_pool_changed() {
    g_exec.cached_samp_pool_valid = false;
    g_exec.cb_ds_dirty = true;
}

void erase_pool_textures(GuestAddr pool, std::uint64_t pool_gpu_va) {
    g_exec.rt_dirty = true;
    for (auto pt = g_pool_textures.begin(); pt != g_pool_textures.end();) {
        if (pt->first.pool_gpu_va == pool_gpu_va) pt = g_pool_textures.erase(pt);
        else ++pt;
    }
    // Never clear g_tex_slots on memory pool finalize (NVN hardware does not clear texture pool descriptors),
    // and never evict textures still referenced by descriptor slots, active render targets, windows, or packaged/BNTX layouts.
    std::unordered_set<const Texture*> live;
    for (const auto& [_, pool_tbl] : g_tex_slots) {
        for (const auto& s : pool_tbl.flat)
            if (s.tex_ptr) live.insert(s.tex_ptr.get());
        for (const auto& [__, s] : pool_tbl.extra)
            if (s.tex_ptr) live.insert(s.tex_ptr.get());
    }
    for (const auto& rt : g_exec.color_tex)
        if (rt) live.insert(rt.get());
    if (g_exec.depth_tex) live.insert(g_exec.depth_tex.get());
    for (const auto& [_, w] : g_windows)
        for (const GuestAddr ta : w.textures)
            if (const auto it = g_textures.find(ta); it != g_textures.end() && it->second) live.insert(it->second.get());
    auto should_erase = [&](const std::shared_ptr<Texture>& t) {
        if (!t) return false;
        const bool same_pool = pool_gpu_va ? (t->pool_gpu_va == pool_gpu_va)
                                           : (t->pool_gpu_va == 0 && t->desc.pool == pool);
        return same_pool && !t->desc.packaged && !t->desc.has_packaged_layout && !live.count(t.get());
    };
    std::erase_if(g_tex_by_id, [&](const auto& kv) { return should_erase(kv.second); });
    std::erase_if(g_textures, [&](const auto& kv) { return should_erase(kv.second); });
}
const bool g_debug_view = [] { const char* v = std::getenv("ARMSVR_NVN_DEBUG_VIEW"); return v && *v == '1'; }();

VkImageSubresourceRange whole(VkImageAspectFlags aspect) { return {aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}; }
Texture* texture_ptr(GuestAddr t) {
    const auto it = g_textures.find(t);
    return it == g_textures.end() ? nullptr : it->second.get();
}
// Pool and offset behind a GPU address (a virtual pool resolves to the physical pool mapped there).
Pool* pool_at(std::uint64_t va, std::uint64_t& offset) {
    Pool* p = find_pool_range(va, offset);
    if (!p) return nullptr;
    if (!p->virt) return p->buffer ? p : nullptr;
    for (auto mp = p->maps.rbegin(); mp != p->maps.rend(); ++mp)
        if (offset >= mp->virt_off && offset - mp->virt_off < mp->size) {
            const auto phys = g_pools.find(mp->physical);
            if (phys == g_pools.end() || !phys->second.buffer) return nullptr;
            offset = mp->phys_off + (offset - mp->virt_off);
            return &phys->second;
        }
    return nullptr;
}
bool blit_supported(VkFormat f, VkFormatFeatureFlags need) {
    static std::unordered_map<VkFormat, VkFormatFeatureFlags> cache;
    auto it = cache.find(f);
    if (it == cache.end()) {
        VkFormatProperties p;
        vkGetPhysicalDeviceFormatProperties(context().physical, f, &p);
        it = cache.emplace(f, p.optimalTilingFeatures).first;
    }
    return (it->second & need) == need;
}
struct Region { std::int32_t x, y, z, w, h, d; };
Region region_of(const std::uint64_t* words) {
    Region r;
    std::memcpy(&r, words, sizeof r);
    return r;
}
VkImageSubresourceLayers layers_of(const Texture& t, std::int32_t z, std::int32_t d, const nvn::TextureViewData* view = nullptr) {
    std::uint32_t mip = 0, base_layer = 0;
    if (view && (view->mask & 1u)) mip = std::min<std::uint32_t>(view->base_level, t.vk_levels - 1);
    const bool is3d = t.desc.target == kTarget3D;
    const std::uint32_t max_layers = is3d ? std::max(1u, t.desc.depth >> mip) : t.vk_layers;
    if (view && (view->mask & 2u)) base_layer = std::min<std::uint32_t>(view->min_layer, max_layers - 1);
    const bool layered = !is3d && t.vk_layers > 1;
    const std::uint32_t layer =
        layered ? std::min<std::uint32_t>(base_layer + static_cast<std::uint32_t>(std::max(0, z)), t.vk_layers - 1) : 0u;
    const std::uint32_t layer_count =
        layered ? std::clamp<std::uint32_t>(static_cast<std::uint32_t>(std::max(1, d)), 1u, t.vk_layers - layer) : 1u;
    return {aspect_of(vk_format(t.desc.format)), mip, layer, layer_count};
}

void debug_view_draw(GuestContext& c, GuestMemory& m, VkCommandBuffer cb) {
    static int logged = 0;
    TexPoolTable* pool_tbl = nullptr;
    if (const auto tpit = g_tex_slots.find(g_exec.texture_pool); tpit != g_tex_slots.end()) pool_tbl = &tpit->second;
    if (logged < 3) {  // what the first draws see: render targets and bound textures
        ++logged;
        std::string tex;
        for (std::uint32_t st = 0; st < 2; ++st) {
            for (std::uint32_t m_bits = g_exec.tex_bound_mask[st]; m_bits; m_bits &= m_bits - 1) {
                const std::uint32_t slot = static_cast<std::uint32_t>(std::countr_zero(m_bits));
                const std::uint64_t handle = g_exec.textures[st][slot];
                char b[96];
                std::snprintf(b, sizeof b, " (stage %u slot %u handle 0x%llx", st, slot, static_cast<unsigned long long>(handle));
                tex += b;
                const TexSlot* s = pool_tbl ? pool_tbl->find(static_cast<std::uint32_t>(handle & 0xFFFFF)) : nullptr;
                if (!s) tex += ": id not registered)";
                else if (const Texture* tt = s->tex_ptr ? s->tex_ptr.get() : texture_ptr(s->texture)) {
                    std::snprintf(b, sizeof b, ": %ux%u fmt 0x%x levels %u target %u packaged %d)", tt->desc.width, tt->desc.height,
                                  tt->desc.format, tt->desc.levels, tt->desc.target, tt->desc.packaged != 0);
                    tex += b;
                } else tex += ": texture object gone)";
            }
        }
        log("nvn debug view: draw with %u color targets (rt0 0x%llx %s), texture pool 0x%llx (%zu slots), textures:%s", g_exec.color_count,
            static_cast<unsigned long long>(g_exec.colors[0]), texture_ptr(g_exec.colors[0]) ? "known" : "unknown",
            static_cast<unsigned long long>(g_exec.texture_pool), pool_tbl ? pool_tbl->approx_count() : 0, tex.c_str());
    }
    Texture* rt = g_exec.color_count ? texture_ptr(g_exec.colors[0]) : nullptr;
    if (!rt) return;
    Texture* src = nullptr;
    if (pool_tbl) {
        for (std::uint32_t m_bits = g_exec.tex_bound_mask[1]; m_bits; m_bits &= m_bits - 1) {
            const std::uint32_t slot = static_cast<std::uint32_t>(std::countr_zero(m_bits));
            const std::uint64_t handle = g_exec.textures[1][slot];
            if (const TexSlot* ts = pool_tbl->find(static_cast<std::uint32_t>(handle & 0xFFFFF))) {
                if ((src = ts->tex_ptr ? ts->tex_ptr.get() : texture_ptr(ts->texture))) break;
            }
        }
    }
    if (!src || src == rt) return;
    upload_contents(c, m, *src);
    ensure_image(c, *rt);
    const VkFormat sf = vk_format(src->desc.format), df = vk_format(rt->desc.format);
    if (is_depth_stencil(sf) || is_depth_stencil(df) || !blit_supported(sf, VK_FORMAT_FEATURE_BLIT_SRC_BIT) ||
        !blit_supported(df, VK_FORMAT_FEATURE_BLIT_DST_BIT))
        return;
    const float* vp = g_exec.viewport;
    VkImageBlit b{};
    b.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    b.srcOffsets[1] = {static_cast<std::int32_t>(src->vk_width), static_cast<std::int32_t>(src->vk_height), 1};
    b.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    const bool has_vp = vp[2] > 0.f && vp[3] != 0.f;
    const float sx = rt->desc.width ? static_cast<float>(rt->vk_width) / static_cast<float>(rt->desc.width) : 1.f;
    const float sy = rt->desc.height ? static_cast<float>(rt->vk_height) / static_cast<float>(rt->desc.height) : 1.f;
    const std::int32_t vpx = static_cast<std::int32_t>(vp[0] * sx), vpy = static_cast<std::int32_t>(vp[1] * sy);
    const std::int32_t vpw = static_cast<std::int32_t>(vp[2] * sx), vph = static_cast<std::int32_t>(std::abs(vp[3]) * sy);
    b.dstOffsets[0] = {has_vp ? vpx : 0, has_vp ? vpy : 0, 0};
    b.dstOffsets[1] = {has_vp ? std::min<std::int32_t>(vpx + vpw, static_cast<std::int32_t>(rt->vk_width))
                              : static_cast<std::int32_t>(rt->vk_width),
                       has_vp ? std::min<std::int32_t>(vpy + vph, static_cast<std::int32_t>(rt->vk_height))
                              : static_cast<std::int32_t>(rt->vk_height),
                       1};
    vkCmdBlitImage(cb, src->image, VK_IMAGE_LAYOUT_GENERAL, rt->image, VK_IMAGE_LAYOUT_GENERAL, 1, &b, VK_FILTER_LINEAR);
    rt->contents = true;
}

// ---- Vulkan pipelines, descriptors, samplers, and real draw execution --------------------------------------
struct ShaderModuleEntry {
    VkShaderModule mod = VK_NULL_HANDLE;
    shader::ShaderIO io;
};
struct ShaderKey {
    std::uint64_t va = 0;
    std::uint32_t int_inputs = 0, sint_inputs = 0, uscaled_inputs = 0, sscaled_inputs = 0, force_outputs = 0;
    bool depth_minus_w = true, write_point_size = false;
    std::uint8_t frag_coord_scale_q = 4;  // 4 = 1.0x, 5 = 1.25x, 6 = 1.5x, 8 = 2.0x
    bool operator==(const ShaderKey&) const = default;
};
struct ShaderKeyHash {
    std::size_t operator()(const ShaderKey& k) const noexcept {
        std::uint64_t h = 14695981039346656037ull;
        auto mix = [&](std::uint64_t v) {
            h ^= v;
            h *= 1099511628211ull;
        };
        mix(k.va);
        mix((std::uint64_t(k.sint_inputs) << 32) | k.int_inputs);
        mix((std::uint64_t(k.sscaled_inputs) << 32) | k.uscaled_inputs);
        mix((std::uint64_t(k.frag_coord_scale_q) << 34) | (std::uint64_t(k.depth_minus_w ? 1 : 0) << 33) |
            (std::uint64_t(k.write_point_size ? 1 : 0) << 32) | k.force_outputs);
        return static_cast<std::size_t>(h);
    }
};
struct AttBlendKey {
    std::uint8_t blend_enable = 0;
    std::uint8_t color_write_mask = 0xF;
    std::uint8_t src_color = 0;
    std::uint8_t dst_color = 0;
    std::uint8_t color_op = 0;
    std::uint8_t src_alpha = 0;
    std::uint8_t dst_alpha = 0;
    std::uint8_t alpha_op = 0;
};
static_assert(sizeof(AttBlendKey) == 8);
struct PipelineKey {
    VkShaderModule vs_mod = VK_NULL_HANDLE;
    VkShaderModule ps_mod = VK_NULL_HANDLE;
    std::uint32_t topo = 0;
    std::uint32_t color_count = 0;
    std::uint32_t depth_fmt = 0;
    std::uint8_t cull_mode = 0;
    std::uint8_t front_face = 0;
    std::uint8_t depth_bias_enable = 0;
    std::uint8_t depth_test = 0;
    std::uint8_t depth_write = 0;
    std::uint8_t depth_compare = 0;
    std::uint8_t stencil_test = 0;
    std::uint8_t front_fail = 0, front_dfail = 0, front_pass = 0, front_cmp = 0;
    std::uint8_t back_fail = 0, back_dfail = 0, back_pass = 0, back_cmp = 0;
    std::uint8_t num_vbinds = 0;
    std::uint8_t num_vattrs = 0;
    std::uint8_t vr_hud_alpha = 0;
    std::uint8_t pad[2]{};
    std::uint32_t color_fmts[8]{};
    AttBlendKey att[8]{};
    VkVertexInputBindingDescription vbinds[32]{};
    VkVertexInputAttributeDescription vattrs[32]{};
};
static_assert(offsetof(PipelineKey, color_fmts) == 48);
bool operator==(const PipelineKey& a, const PipelineKey& b) {
    if (std::memcmp(&a, &b, offsetof(PipelineKey, color_fmts)) != 0) return false;
    const std::uint32_t cc = std::min<std::uint32_t>(a.color_count, 8u);
    if (cc && (std::memcmp(a.color_fmts, b.color_fmts, cc * sizeof(a.color_fmts[0])) != 0 ||
               std::memcmp(a.att, b.att, cc * sizeof(a.att[0])) != 0))
        return false;
    if (a.num_vbinds && std::memcmp(a.vbinds, b.vbinds, a.num_vbinds * sizeof(a.vbinds[0])) != 0) return false;
    if (a.num_vattrs && std::memcmp(a.vattrs, b.vattrs, a.num_vattrs * sizeof(a.vattrs[0])) != 0) return false;
    return true;
}
struct PipelineKeyHash {
    std::size_t operator()(const PipelineKey& k) const noexcept {
        std::uint64_t h = 14695981039346656037ull;
        auto mix_bytes = [&](const void* p, std::size_t n) {
            const auto* b = static_cast<const std::uint8_t*>(p);
            std::size_t i = 0;
            for (; i + 8 <= n; i += 8) {
                std::uint64_t w;
                std::memcpy(&w, b + i, 8);
                h ^= w;
                h *= 1099511628211ull;
            }
            for (; i < n; ++i) {
                h ^= b[i];
                h *= 1099511628211ull;
            }
        };
        mix_bytes(&k, offsetof(PipelineKey, color_fmts));
        const std::uint32_t cc = std::min<std::uint32_t>(k.color_count, 8u);
        if (cc) {
            mix_bytes(k.color_fmts, cc * sizeof(k.color_fmts[0]));
            mix_bytes(k.att, cc * sizeof(k.att[0]));
        }
        if (k.num_vbinds) mix_bytes(k.vbinds, k.num_vbinds * sizeof(k.vbinds[0]));
        if (k.num_vattrs) mix_bytes(k.vattrs, k.num_vattrs * sizeof(k.vattrs[0]));
        return static_cast<std::size_t>(h);
    }
};

// 4 in-flight submit slots allow 2 complete VR stereo frames (Eye 0 + Eye 1 x 2) to overlap on GPU without stalls.
constexpr std::uint32_t kFramesInFlight = 4;
constexpr std::uint64_t kUboSliceSize = 32u << 20;
constexpr std::uint64_t kUboRingSize = kUboSliceSize * kFramesInFlight;
constexpr std::uint64_t kUploadSliceSize = 16u << 20;
constexpr std::uint64_t kUploadRingSize = kUploadSliceSize * kFramesInFlight;
struct SamplerCacheKey {
    SamplerState state{};
    std::uint8_t aniso_override = 0;
    auto operator<=>(const SamplerCacheKey&) const = default;
};
struct PipeInfra {
    struct FrameSlot {
        static constexpr std::uint32_t kDsBatchSize = 32;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkCommandBuffer setup_cb = VK_NULL_HANDLE;
        bool setup_has_cmds = false;
        VkFence fence = VK_NULL_HANDLE;
        VkDescriptorPool desc_pool = VK_NULL_HANDLE;
        VkDescriptorSet ds_batch[kDsBatchSize]{};
        std::uint32_t ds_batch_pos = 0;
        std::uint32_t ds_batch_cnt = 0;
        nvn::UboSliceAllocator ubo;
        nvn::UboSliceAllocator upload;
        std::vector<std::unique_ptr<HostBuffer>> upload_overflow;
        std::vector<ExecState::PendingReadback> readbacks;
        std::vector<ExecState::TempImage> temp_images;
    };
    bool ready = false;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_batch[FrameSlot::kDsBatchSize]{};
    VkPipelineLayout layout = VK_NULL_HANDLE;
    FrameSlot frames[kFramesInFlight]{};
    nvn::FrameRingState<kFramesInFlight> ring;
    std::uint32_t active_slot = 0;
    HostBuffer dummy_buf;
    HostBuffer ubo_ring;
    HostBuffer upload_ring;
    VkImage dummy_img_1d = VK_NULL_HANDLE, dummy_img_2d = VK_NULL_HANDLE, dummy_img_3d = VK_NULL_HANDLE;
    VkDeviceMemory dummy_mem_1d = VK_NULL_HANDLE, dummy_mem_2d = VK_NULL_HANDLE, dummy_mem_3d = VK_NULL_HANDLE;
    VkImageView dummy_views[8] = {};  // indexed by shader::TexDim
    VkSampler default_sampler = VK_NULL_HANDLE;
    std::unordered_map<ShaderKey, ShaderModuleEntry, ShaderKeyHash> shaders;
    std::map<SamplerCacheKey, VkSampler> samplers;
    std::unordered_map<PipelineKey, VkPipeline, PipelineKeyHash> pipelines;
    std::uint64_t pipelines_created = 0;
    std::uint64_t pipelines_saved_at = 0;
    std::chrono::steady_clock::time_point last_pipeline_create_tp{};
    std::chrono::steady_clock::time_point last_cache_save_tp{};
} g_pipe;

struct RetiredVulkan {
    std::uint64_t serial = 0;
    VkImage image = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    std::vector<VkImageView> views;
};
std::deque<RetiredVulkan> g_retired_vk;
PipeInfra::FrameSlot* g_active_submit_slot = nullptr;

bool in_active_queue_submit() { return g_active_submit_slot != nullptr; }

VkCommandBuffer begin_or_get_setup_cb() {
    auto& slot = *g_active_submit_slot;
    if (!slot.setup_has_cmds) {
        vkResetCommandBuffer(slot.setup_cb, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(slot.setup_cb, &bi);
        slot.setup_has_cmds = true;
    }
    return slot.setup_cb;
}

bool alloc_upload_staging(std::uint64_t bytes, std::uint64_t align, VkBuffer& out_buf, std::uint64_t& out_off,
                          void*& out_ptr) {
    auto& slot = *g_active_submit_slot;
    const std::uint64_t req_align = std::lcm<std::uint64_t>(4u, std::max<std::uint64_t>(1u, align));
    const bool pow2 = (req_align & (req_align - 1)) == 0;
    if (g_pipe.upload_ring.buffer && g_pipe.upload_ring.data) {
        if (pow2) {
            const std::uint64_t roff = slot.upload.alloc(bytes, std::max<std::uint64_t>(16u, req_align));
            if (roff != UINT64_MAX) {
                out_buf = g_pipe.upload_ring.buffer;
                out_off = roff;
                out_ptr = static_cast<std::uint8_t*>(g_pipe.upload_ring.data) + roff;
                return true;
            }
        } else {
            const std::uint64_t roff = slot.upload.alloc(bytes + req_align, 16u);
            if (roff != UINT64_MAX) {
                const std::uint64_t pad = (req_align - (roff % req_align)) % req_align;
                out_buf = g_pipe.upload_ring.buffer;
                out_off = roff + pad;
                out_ptr = static_cast<std::uint8_t*>(g_pipe.upload_ring.data) + out_off;
                return true;
            }
        }
    }
    auto hb = std::make_unique<HostBuffer>();
    if (!hb->create(std::max<std::uint64_t>(1u, bytes), VK_BUFFER_USAGE_TRANSFER_SRC_BIT)) return false;
    out_buf = hb->buffer;
    out_off = 0;
    out_ptr = hb->data;
    slot.upload_overflow.push_back(std::move(hb));
    return true;
}

std::uint64_t safe_completed_submit_serial() {
    if (!g_pipe.ready) return g_submit_serial;
    std::uint64_t s = g_pipe.ring.completed_serial;
    for (std::uint32_t i = 0; i < kFramesInFlight; ++i) {
        if (g_pipe.ring.slots[i].in_flight && g_pipe.ring.slots[i].submit_serial > 0)
            s = std::min(s, g_pipe.ring.slots[i].submit_serial - 1);
    }
    return s;
}

bool all_ring_slots_idle() {
    if (!g_pipe.ready) return true;
    for (std::uint32_t i = 0; i < kFramesInFlight; ++i)
        if (g_pipe.ring.slots[i].in_flight) return false;
    return true;
}

void destroy_vulkan_now(VkImage img, VkBuffer buf, VkDeviceMemory mem, const std::vector<VkImageView>& views) {
    VkDevice dev = context().device;
    if (!dev) return;
    for (VkImageView v : views)
        if (v) vkDestroyImageView(dev, v, nullptr);
    if (img) vkDestroyImage(dev, img, nullptr);
    if (buf) vkDestroyBuffer(dev, buf, nullptr);
    if (mem) vkFreeMemory(dev, mem, nullptr);
}

void drain_retired_vulkan(bool force_all) {
    if (g_retired_vk.empty()) return;
    const std::uint64_t safe = safe_completed_submit_serial();
    while (!g_retired_vk.empty()) {
        if (!force_all && g_retired_vk.front().serial > safe) break;
        RetiredVulkan rv = std::move(g_retired_vk.front());
        g_retired_vk.pop_front();
        destroy_vulkan_now(rv.image, rv.buffer, rv.memory, rv.views);
    }
}

void poll_completed_frames(GuestMemory* m);
void retire_vulkan_resources(VkImage img, VkBuffer buf, VkDeviceMemory mem, std::vector<VkImageView> views) {
    if (!context().device) return;
    if (!in_active_queue_submit()) {
        poll_completed_frames(nullptr);
        if (all_ring_slots_idle()) {
            destroy_vulkan_now(img, buf, mem, views);
            return;
        }
    }
    g_retired_vk.push_back({g_submit_serial, img, buf, mem, std::move(views)});
}

void maybe_flush_pipeline_cache() {
    if (g_pipe.pipelines_created <= g_pipe.pipelines_saved_at) return;
    const auto now = std::chrono::steady_clock::now();
    const auto since_create = now - g_pipe.last_pipeline_create_tp;
    const auto since_save = g_pipe.last_cache_save_tp.time_since_epoch().count() ? (now - g_pipe.last_cache_save_tp)
                                                                                 : std::chrono::seconds(60);
    const std::uint64_t delta = g_pipe.pipelines_created - g_pipe.pipelines_saved_at;
    const bool first_save = (g_pipe.pipelines_saved_at == 0) && delta >= 32 && since_create >= std::chrono::seconds(2);
    const bool settled = since_create >= std::chrono::seconds(5) && since_save >= std::chrono::seconds(30);
    const bool checkpoint = delta >= 128 && since_create >= std::chrono::milliseconds(500) && since_save >= std::chrono::seconds(30);
    if (!first_save && !settled && !checkpoint) return;
    if (context().save_pipeline_cache_async()) {
        g_pipe.pipelines_saved_at = g_pipe.pipelines_created;
        g_pipe.last_cache_save_tp = now;
    }
}

std::uint64_t alloc_ubo_ring(std::uint64_t bytes, std::uint64_t align, void*& out_ptr) {
    auto& slot = g_pipe.frames[g_pipe.active_slot];
    const std::uint64_t roff = slot.ubo.alloc(bytes, align);
    if (roff == UINT64_MAX) {
        out_ptr = nullptr;
        static bool warned = false;
        if (!warned) {
            warned = true;
            log("nvn: ubo_ring overflow (off=0x%llx bytes=0x%llx cap=0x%llx)",
                static_cast<unsigned long long>(slot.ubo.offset), static_cast<unsigned long long>(bytes),
                static_cast<unsigned long long>(slot.ubo.capacity));
        }
        return UINT64_MAX;
    }
    out_ptr = static_cast<std::uint8_t*>(g_pipe.ubo_ring.data) + roff;
    return roff;
}

VkImage create_temp_image_2d(VkFormat fmt, std::uint32_t w, std::uint32_t h, std::uint32_t layers,
                              VkImageUsageFlags usage, std::vector<ExecState::TempImage>& owner) {
    auto& vc = context();
    VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = fmt;
    ii.extent = {std::max(1u, w), std::max(1u, h), 1u};
    ii.mipLevels = 1;
    ii.arrayLayers = std::max(1u, layers);
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = usage;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImage img = VK_NULL_HANDLE;
    if (vkCreateImage(vc.device, &ii, nullptr, &img) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(vc.device, img, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = vc.memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(vc.device, &ai, nullptr, &mem) != VK_SUCCESS ||
        vkBindImageMemory(vc.device, img, mem, 0) != VK_SUCCESS) {
        vkDestroyImage(vc.device, img, nullptr);
        if (mem) vkFreeMemory(vc.device, mem, nullptr);
        return VK_NULL_HANDLE;
    }
    owner.push_back({img, mem});
    return img;
}

void complete_frame_slot(std::uint32_t idx, GuestMemory* m) {
    auto& slot = g_pipe.frames[idx];
    if (!g_pipe.ring.slots[idx].in_flight) return;
    if (m && !slot.readbacks.empty()) {
        for (const auto& rb : slot.readbacks)
            if (rb.staging && rb.staging->data && m->contains(rb.dst, rb.bytes))
                std::memcpy(m->host(rb.dst), rb.staging->data, static_cast<std::size_t>(rb.bytes));
    }
    slot.readbacks.clear();
    for (const auto& ti : slot.temp_images) {
        if (ti.image) vkDestroyImage(context().device, ti.image, nullptr);
        if (ti.memory) vkFreeMemory(context().device, ti.memory, nullptr);
    }
    slot.temp_images.clear();
    slot.upload_overflow.clear();
    slot.setup_has_cmds = false;
    g_pipe.ring.mark_completed(idx);
    drain_retired_vulkan(false);
}

void poll_completed_frames(GuestMemory* m) {
    if (!g_pipe.ready) return;
    VkDevice dev = context().device;
    for (std::uint32_t i = 0; i < kFramesInFlight; ++i)
        if (g_pipe.ring.slots[i].in_flight && vkGetFenceStatus(dev, g_pipe.frames[i].fence) == VK_SUCCESS)
            complete_frame_slot(i, m);
    drain_retired_vulkan(false);
}

void wait_frame_slot(GuestContext& c, GuestMemory* m, std::uint32_t idx) {
    if (!g_pipe.ready || !g_pipe.ring.slots[idx].in_flight) return;
    const VkDevice dev = context().device;
    const VkFence fence = g_pipe.frames[idx].fence;
    VkResult wr = VK_SUCCESS;
    if (vkGetFenceStatus(dev, fence) != VK_SUCCESS) {
        // Release nvn_mutex() while waiting on the GPU fence so guest worker threads can
        // continue recording next-frame NVN command lists in parallel with GPU execution.
        nvn::nvn_mutex().unlock();
        struct RelockGuard {
            ~RelockGuard() { nvn::nvn_mutex().lock(); }
        } relock;
        wr = vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
    }
    if (wr != VK_SUCCESS) fail(c, "vkWaitForFences failed");
    if (g_pipe.ready && g_pipe.ring.slots[idx].in_flight) complete_frame_slot(idx, m);
}

void mark_all_frames_idle(GuestMemory* m) {
    if (!g_pipe.ready) return;
    for (std::uint32_t i = 0; i < kFramesInFlight; ++i) complete_frame_slot(i, m);
    drain_retired_vulkan(true);
}

std::uint32_t wait_for_serial(GuestMemory* m, std::uint64_t target_serial, std::uint64_t timeout_ns) {
    if (!g_pipe.ready || target_serial == 0 || target_serial <= g_pipe.ring.completed_serial)
        return kSyncAlreadySignaled;
    poll_completed_frames(m);
    if (target_serial <= g_pipe.ring.completed_serial) return kSyncAlreadySignaled;
    const int idx = g_pipe.ring.find_slot_for_serial(target_serial);
    if (idx < 0) return kSyncAlreadySignaled;
    if (timeout_ns == 0) return kSyncTimeoutExpired;
    const VkDevice dev = context().device;
    const VkFence fence = g_pipe.frames[idx].fence;
    VkResult wr = VK_NOT_READY;
    {
        // Release nvn_mutex() during blocking nvnSyncWait so Presentation Thread / workers
        // are never stalled behind a guest thread waiting on an in-flight GPU fence.
        nvn::nvn_mutex().unlock();
        struct RelockGuard {
            ~RelockGuard() { nvn::nvn_mutex().lock(); }
        } relock;
        wr = vkWaitForFences(dev, 1, &fence, VK_TRUE, timeout_ns);
    }
    if (!g_pipe.ready) return kSyncConditionSatisfied;
    if (wr == VK_SUCCESS) {
        if (g_pipe.ring.slots[idx].in_flight && g_pipe.ring.slots[idx].submit_serial == target_serial)
            complete_frame_slot(static_cast<std::uint32_t>(idx), m);
        poll_completed_frames(m);
        return kSyncConditionSatisfied;
    }
    return kSyncTimeoutExpired;
}

VkImageView dummy_view_for(shader::TexDim d = shader::TexDim::Tex2D) {
    const auto idx = static_cast<std::size_t>(d);
    return idx < 8 && g_pipe.dummy_views[idx] ? g_pipe.dummy_views[idx]
                                              : g_pipe.dummy_views[static_cast<std::size_t>(shader::TexDim::Tex2D)];
}

void ensure_pipe_infra(GuestContext& c) {
    if (g_pipe.ready) return;
    auto& vc = context();
    std::vector<VkDescriptorSetLayoutBinding> b;
    for (std::uint32_t i = 0; i < shader::kNumBanks; ++i) {
        b.push_back({shader::kUboBindingBase[0] + i, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr});
        b.push_back({shader::kUboBindingBase[1] + i, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr});
    }
    for (std::uint32_t st = 0; st < 2; ++st)
        for (std::uint32_t i = 0; i < shader::kMaxTexSlots; ++i)
            b.push_back({shader::kTexBindingBase[st] + i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                         st == 0 ? VK_SHADER_STAGE_VERTEX_BIT : VK_SHADER_STAGE_FRAGMENT_BIT, nullptr});
    VkDescriptorSetLayoutCreateInfo dsli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dsli.bindingCount = static_cast<std::uint32_t>(b.size());
    dsli.pBindings = b.data();
    if (vkCreateDescriptorSetLayout(vc.device, &dsli, nullptr, &g_pipe.dsl) != VK_SUCCESS) fail(c, "cannot create descriptor set layout");
    for (auto& l : g_pipe.dsl_batch) l = g_pipe.dsl;

    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &g_pipe.dsl;
    if (vkCreatePipelineLayout(vc.device, &pli, nullptr, &g_pipe.layout) != VK_SUCCESS) fail(c, "cannot create pipeline layout");

    const VkDescriptorPoolSize sizes[2] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 32768 * 12},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 32768 * 16},
    };
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 32768;
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = sizes;
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = vc.pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    for (std::uint32_t i = 0; i < kFramesInFlight; ++i) {
        auto& fs = g_pipe.frames[i];
        if (vkCreateDescriptorPool(vc.device, &dpi, nullptr, &fs.desc_pool) != VK_SUCCESS)
            fail(c, "cannot create descriptor pool");
        if (vkCreateFence(vc.device, &fi, nullptr, &fs.fence) != VK_SUCCESS)
            fail(c, "cannot create frame fence");
        if (vkAllocateCommandBuffers(vc.device, &cbai, &fs.cb) != VK_SUCCESS)
            fail(c, "cannot allocate frame command buffer");
        if (vkAllocateCommandBuffers(vc.device, &cbai, &fs.setup_cb) != VK_SUCCESS)
            fail(c, "cannot allocate frame setup command buffer");
        fs.ubo = {std::uint64_t(i) * kUboSliceSize, kUboSliceSize, 0};
        fs.upload = {std::uint64_t(i) * kUploadSliceSize, kUploadSliceSize, 0};
    }

    if (!g_pipe.dummy_buf.create(0x10000, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT))
        fail(c, "cannot create dummy buffer");
    std::memset(g_pipe.dummy_buf.data, 0, 0x10000);
    const float def_attr[4] = {0.f, 0.f, 0.f, 1.f};
    std::memcpy(static_cast<std::uint8_t*>(g_pipe.dummy_buf.data) + 0xFF00, def_attr, 16);
    if (!g_pipe.ubo_ring.create(kUboRingSize, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                                                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT))
        fail(c, "cannot create ubo ring buffer");
    if (!g_pipe.upload_ring.create(kUploadRingSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT))
        fail(c, "cannot create upload staging ring buffer");

    auto make_dummy = [&](VkImageType type, std::uint32_t layers, VkImageCreateFlags flags, VkImage& img, VkDeviceMemory& mem) {
        VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ii.flags = flags;
        ii.imageType = type;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {1, 1, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = layers;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (vkCreateImage(vc.device, &ii, nullptr, &img) != VK_SUCCESS) fail(c, "cannot create dummy image");
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(vc.device, img, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = vc.memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (vkAllocateMemory(vc.device, &ai, nullptr, &mem) != VK_SUCCESS || vkBindImageMemory(vc.device, img, mem, 0) != VK_SUCCESS)
            fail(c, "cannot allocate dummy image");
        vc.one_shot([&](VkCommandBuffer cb) {
            VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bar.image = img;
            bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &bar);
            VkClearColorValue zero{};
            vkCmdClearColorImage(cb, img, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &bar.subresourceRange);
        });
    };
    make_dummy(VK_IMAGE_TYPE_1D, 1, 0, g_pipe.dummy_img_1d, g_pipe.dummy_mem_1d);
    make_dummy(VK_IMAGE_TYPE_2D, 6, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, g_pipe.dummy_img_2d, g_pipe.dummy_mem_2d);
    make_dummy(VK_IMAGE_TYPE_3D, 1, 0, g_pipe.dummy_img_3d, g_pipe.dummy_mem_3d);

    auto make_dummy_view = [&](shader::TexDim dim, VkImage img, VkImageViewType vt, std::uint32_t layers) {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = img;
        vi.viewType = vt;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
        if (vkCreateImageView(vc.device, &vi, nullptr, &g_pipe.dummy_views[static_cast<std::size_t>(dim)]) != VK_SUCCESS)
            fail(c, "cannot create dummy image view");
    };
    make_dummy_view(shader::TexDim::Tex1D, g_pipe.dummy_img_1d, VK_IMAGE_VIEW_TYPE_1D, 1);
    make_dummy_view(shader::TexDim::Tex1DArray, g_pipe.dummy_img_1d, VK_IMAGE_VIEW_TYPE_1D_ARRAY, 1);
    make_dummy_view(shader::TexDim::Tex2D, g_pipe.dummy_img_2d, VK_IMAGE_VIEW_TYPE_2D, 1);
    make_dummy_view(shader::TexDim::Tex2DArray, g_pipe.dummy_img_2d, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 1);
    make_dummy_view(shader::TexDim::Tex3D, g_pipe.dummy_img_3d, VK_IMAGE_VIEW_TYPE_3D, 1);
    make_dummy_view(shader::TexDim::Cube, g_pipe.dummy_img_2d, VK_IMAGE_VIEW_TYPE_CUBE, 6);
    make_dummy_view(shader::TexDim::CubeArray, g_pipe.dummy_img_2d, VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, 6);
    g_pipe.dummy_views[0] = g_pipe.dummy_views[static_cast<std::size_t>(shader::TexDim::Tex2D)];

    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.maxLod = VK_LOD_CLAMP_NONE;
    if (vkCreateSampler(vc.device, &si, nullptr, &g_pipe.default_sampler) != VK_SUCCESS) fail(c, "cannot create default sampler");
    g_pipe.ready = true;
}

shader::TexDim default_tex_dim(std::uint32_t tg) {
    switch (tg) {
        case kTarget1D: return shader::TexDim::Tex1D;
        case kTarget1DArray: return shader::TexDim::Tex1DArray;
        case kTarget2DArray: return shader::TexDim::Tex2DArray;
        case kTarget3D: return shader::TexDim::Tex3D;
        case kTargetCube: return shader::TexDim::Cube;
        case kTargetCubeArray: return shader::TexDim::CubeArray;
        default: return shader::TexDim::Tex2D;
    }
}

VkFormat resolve_view_format(const Texture& t, const nvn::TextureViewData* view, std::uint32_t* out_nvn = nullptr) {
    if (out_nvn) *out_nvn = t.desc.format;
    const VkFormat base = vk_format(t.desc.format);
    if (view && (view->mask & 4u)) {
        const std::uint32_t nf = view->format;
        const VkFormat vf = vk_format(nf);
        if (vf != VK_FORMAT_UNDEFINED && !is_depth_stencil(base) && !is_depth_stencil(vf) &&
            is_compressed(base) == is_compressed(vf) && format_bytes(t.desc.format) == format_bytes(nf)) {
            if (out_nvn) *out_nvn = nf;
            return vf;
        }
    }
    return base;
}

VkComponentSwizzle map_swizzle(std::uint8_t s) {
    switch (s) {
        case 0: return VK_COMPONENT_SWIZZLE_ZERO;
        case 1: return VK_COMPONENT_SWIZZLE_ONE;
        case 2: return VK_COMPONENT_SWIZZLE_R;
        case 3: return VK_COMPONENT_SWIZZLE_G;
        case 4: return VK_COMPONENT_SWIZZLE_B;
        case 5: return VK_COMPONENT_SWIZZLE_A;
        default: return VK_COMPONENT_SWIZZLE_IDENTITY;
    }
}

VkImageView ensure_rt_view(GuestContext& c, Texture& t, const nvn::TextureViewData* view = nullptr,
                           std::uint32_t* out_w = nullptr, std::uint32_t* out_h = nullptr, VkFormat* out_fmt = nullptr,
                           std::uint32_t* out_log_w = nullptr, std::uint32_t* out_log_h = nullptr) {
    ensure_image(c, t);
    const VkFormat fmt = resolve_view_format(t, view);
    if (t.desc.target == kTarget1D || t.desc.target == kTarget1DArray ||
        (t.desc.target == kTarget3D && (is_compressed(fmt) || is_depth_stencil(fmt))))
        return VK_NULL_HANDLE;
    std::uint32_t base_mip = 0;
    if (view && (view->mask & 1u)) base_mip = std::min<std::uint32_t>(view->base_level, t.vk_levels - 1);
    const std::uint32_t max_layers =
        (t.desc.target == kTarget3D) ? std::max(1u, t.desc.depth >> base_mip) : t.vk_layers;
    std::uint32_t base_layer = 0;
    if (view && (view->mask & 2u)) base_layer = std::min<std::uint32_t>(view->min_layer, max_layers - 1);
    if (out_w) *out_w = std::max(1u, t.vk_width >> base_mip);
    if (out_h) *out_h = std::max(1u, t.vk_height >> base_mip);
    if (out_log_w) *out_log_w = std::max(1u, t.desc.width >> base_mip);
    if (out_log_h) *out_log_h = std::max(1u, t.desc.height >> base_mip);
    if (out_fmt) *out_fmt = fmt;
    const VkImageAspectFlags asp = aspect_of(fmt);
    const Texture::ViewKey key{VK_IMAGE_VIEW_TYPE_2D, fmt, base_mip, 1, base_layer, 1, asp};
    if (const auto it = t.views.find(key); it != t.views.end()) return it->second;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = t.image;
    vi.viewType = key.vt;
    vi.format = key.fmt;
    vi.subresourceRange = {key.aspect, key.base_mip, key.mip_count, key.base_layer, key.layer_count};
    VkImageView v = VK_NULL_HANDLE;
    if (vkCreateImageView(context().device, &vi, nullptr, &v) != VK_SUCCESS) fail(c, "vkCreateImageView failed");
    return t.views.emplace(key, v).first->second;
}

VkImageView ensure_sampled_view(GuestContext& c, Texture& t, shader::TexDim dim, const nvn::TextureViewData* view = nullptr) {
    ensure_image(c, t);
    std::uint32_t tg = t.desc.target;
    if (view && (view->mask & 32u)) tg = view->target;
    if (dim == shader::TexDim::None) dim = default_tex_dim(tg);
    if (static_cast<std::size_t>(dim) >= 8) return dummy_view_for();

    const std::uint32_t orig_tg = t.desc.target;
    std::uint32_t eff_nvn_fmt = t.desc.format;
    const VkFormat fmt = resolve_view_format(t, view, &eff_nvn_fmt);
    const bool is1d = orig_tg == kTarget1D || orig_tg == kTarget1DArray;
    const bool is3d = orig_tg == kTarget3D;
    const bool is_cube = orig_tg == kTargetCube || orig_tg == kTargetCubeArray ||
                         (orig_tg == kTarget2DArray && t.desc.width == t.desc.height && t.vk_layers >= 6);
    const bool is2d_compat = !is1d && (!is3d || (!is_compressed(fmt) && !is_depth_stencil(fmt)));

    std::uint32_t base_mip = 0, req_levels = 0;
    if (view && (view->mask & 1u)) {
        base_mip = view->base_level;
        req_levels = view->num_levels;
    }
    base_mip = std::min<std::uint32_t>(base_mip, t.vk_levels - 1);
    std::uint32_t levels = req_levels ? std::clamp<std::uint32_t>(req_levels, 1u, t.vk_levels - base_mip) : (t.vk_levels - base_mip);

    const std::uint32_t max_layers = is3d ? std::max(1u, t.desc.depth) : t.vk_layers;
    std::uint32_t base_layer = 0, req_layers = 0;
    if (view && (view->mask & 2u)) {
        base_layer = view->min_layer;
        req_layers = view->num_layers;
    }

    VkImageViewType vt = VK_IMAGE_VIEW_TYPE_2D;
    std::uint32_t layers = 1;
    bool ok = false;
    switch (dim) {
        case shader::TexDim::Tex1D:
            ok = is1d;
            vt = VK_IMAGE_VIEW_TYPE_1D;
            base_layer = 0;
            break;
        case shader::TexDim::Tex1DArray:
            ok = is1d;
            vt = VK_IMAGE_VIEW_TYPE_1D_ARRAY;
            base_layer = std::min<std::uint32_t>(base_layer, max_layers - 1);
            layers = req_layers ? std::clamp<std::uint32_t>(req_layers, 1u, max_layers - base_layer) : (max_layers - base_layer);
            break;
        case shader::TexDim::Tex2D:
            ok = is2d_compat;
            vt = VK_IMAGE_VIEW_TYPE_2D;
            if (is3d) base_mip = 0, levels = 1;
            base_layer = std::min<std::uint32_t>(base_layer, max_layers - 1);
            break;
        case shader::TexDim::Tex2DArray:
            ok = is2d_compat;
            vt = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            if (is3d) base_mip = 0, levels = 1;
            base_layer = std::min<std::uint32_t>(base_layer, max_layers - 1);
            layers = req_layers ? std::clamp<std::uint32_t>(req_layers, 1u, max_layers - base_layer) : (max_layers - base_layer);
            break;
        case shader::TexDim::Tex3D:
            ok = is3d;
            vt = VK_IMAGE_VIEW_TYPE_3D;
            base_layer = 0;
            break;
        case shader::TexDim::Cube:
            ok = is_cube && max_layers >= 6;
            vt = VK_IMAGE_VIEW_TYPE_CUBE;
            base_layer = (base_layer + 6 <= max_layers) ? base_layer : 0;
            layers = 6;
            break;
        case shader::TexDim::CubeArray:
            ok = is_cube && max_layers >= 6;
            vt = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
            base_layer = std::min<std::uint32_t>(base_layer, max_layers - 1);
            layers = ((req_layers ? std::min<std::uint32_t>(req_layers, max_layers - base_layer) : (max_layers - base_layer)) / 6) * 6;
            if (layers < 6) ok = false;
            break;
        default: break;
    }
    if (!ok) return dummy_view_for(dim);

    VkImageAspectFlags asp = aspect_of(fmt);
    if ((asp & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) ==
        (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
        asp = (view && (view->mask & 16u) && view->ds_mode == 1) ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
    } else if (asp & VK_IMAGE_ASPECT_DEPTH_BIT) {
        asp = VK_IMAGE_ASPECT_DEPTH_BIT;
    }

    std::array<std::uint8_t, 4> swz = {2, 3, 4, 5};
    if (asp == VK_IMAGE_ASPECT_COLOR_BIT) {
        if (view && (view->mask & 8u)) {
            for (int k = 0; k < 4; ++k) swz[k] = static_cast<std::uint8_t>(view->swizzle[k] & 7u);
        } else {
            swz = t.desc.swizzle;
        }
        if ((eff_nvn_fmt == 0x37 || eff_nvn_fmt == 0x99 || eff_nvn_fmt == 0x9B || eff_nvn_fmt == 0x9D) && swz[3] == 5)
            swz[3] = 1;
    }

    const Texture::ViewKey key{vt, fmt, base_mip, levels, base_layer, layers, asp, swz};
    if (const auto it = t.views.find(key); it != t.views.end()) return it->second;

    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = t.image;
    vi.viewType = key.vt;
    vi.format = key.fmt;
    if (asp == VK_IMAGE_ASPECT_COLOR_BIT && swz != std::array<std::uint8_t, 4>{2, 3, 4, 5})
        vi.components = {map_swizzle(swz[0]), map_swizzle(swz[1]), map_swizzle(swz[2]), map_swizzle(swz[3])};
    vi.subresourceRange = {key.aspect, key.base_mip, key.mip_count, key.base_layer, key.layer_count};
    VkImageView v = VK_NULL_HANDLE;
    if (vkCreateImageView(context().device, &vi, nullptr, &v) != VK_SUCCESS) fail(c, "vkCreateImageView failed");
    return t.views.emplace(key, v).first->second;
}

void texture_write_texels(GuestContext& c, GuestMemory& m, GuestAddr obj, bool strided) {
    const std::shared_ptr<Texture> tp = find_texture(m, obj);
    if (!tp || !c.x[2] || !m.contains(c.x[2], 24) || !c.x[3]) return;
    Region rg{};
    std::memcpy(&rg, m.host(c.x[2]), sizeof rg);
    if (rg.w <= 0 || rg.h < 0 || rg.d < 0) return;

    tp->cpu_uploaded = true;
    const nvn::TextureViewData view = c.x[1] ? nvn::snapshot_texture_view(m, c.x[1]) : nvn::TextureViewData{};
    if (tp->image && tp->res_scale_q > 4u && !tp->is_window_tex && !(view.mask & 1u) && rg.x == 0 && rg.y == 0 &&
        static_cast<std::uint32_t>(rg.w) == tp->desc.width &&
        static_cast<std::uint32_t>(std::max(1, rg.h)) == tp->desc.height) {
        reset_texture_to_unscaled(*tp);
    }
    ensure_image(c, *tp);
    const VkFormat fmt = vk_format(tp->desc.format);
    if (fmt == VK_FORMAT_UNDEFINED || is_depth_stencil(fmt)) return;

    const bool is1d = tp->desc.target == kTarget1D || tp->desc.target == kTarget1DArray;
    const bool is3d = tp->desc.target == kTarget3D;
    const bool layered = !is3d && tp->vk_layers > 1;
    const std::uint32_t block = is_compressed(fmt) ? 4u : 1u;
    const std::uint32_t bpb = format_bytes(tp->desc.format);

    std::uint32_t base_mip = 0;
    if (view.mask & 1u) base_mip = std::min<std::uint32_t>(view.base_level, tp->vk_levels - 1);
    const std::uint32_t max_layers = is3d ? std::max(1u, tp->desc.depth >> base_mip) : tp->vk_layers;
    std::uint32_t base_layer = 0;
    if (view.mask & 2u) base_layer = std::min<std::uint32_t>(view.min_layer, max_layers - 1);

    const std::uint32_t mip_w = std::max(1u, tp->desc.width >> base_mip);
    const std::uint32_t mip_h = is1d ? 1u : std::max(1u, tp->desc.height >> base_mip);
    const std::uint32_t mip_d = is3d ? std::max(1u, tp->desc.depth >> base_mip) : tp->vk_layers;
    if (rg.x < 0 || rg.y < 0 || rg.z < 0 || static_cast<std::uint32_t>(rg.x) >= mip_w || static_cast<std::uint32_t>(rg.y) >= mip_h)
        return;

    const std::uint32_t w = std::min<std::uint32_t>(static_cast<std::uint32_t>(rg.w), mip_w - static_cast<std::uint32_t>(rg.x));
    const std::uint32_t h =
        std::min<std::uint32_t>(static_cast<std::uint32_t>(std::max(1, rg.h)), mip_h - static_cast<std::uint32_t>(rg.y));
    std::uint32_t d = static_cast<std::uint32_t>(std::max(1, rg.d));
    std::uint32_t target_layer = base_layer;
    std::int32_t target_z = 0;
    if (is3d) {
        const std::uint32_t z_off = base_layer + static_cast<std::uint32_t>(rg.z);
        if (z_off >= mip_d) return;
        d = std::min<std::uint32_t>(d, mip_d - z_off);
        target_z = static_cast<std::int32_t>(z_off);
    } else {
        target_layer = base_layer + (layered ? static_cast<std::uint32_t>(rg.z) : 0u);
        if (target_layer >= tp->vk_layers) return;
        d = std::min<std::uint32_t>(d, tp->vk_layers - target_layer);
    }
    if (!w || !h || !d) return;

    const std::uint64_t tight_row = ((std::uint64_t(w) + block - 1) / block) * bpb;
    const std::uint64_t rows = (std::uint64_t(h) + block - 1) / block;
    const std::int64_t arg_row = strided ? static_cast<std::int64_t>(c.x[4]) : 0;
    const std::int64_t arg_img = strided ? static_cast<std::int64_t>(c.x[5]) : 0;
    if (arg_row < 0 || arg_img < 0) return;
    const std::uint64_t src_row = arg_row > 0 ? static_cast<std::uint64_t>(arg_row) : tight_row;
    const std::uint64_t src_img = arg_img > 0 ? static_cast<std::uint64_t>(arg_img) : src_row * rows;
    const std::uint64_t total_src = (d > 0 && rows > 0) ? ((d - 1) * src_img + (rows - 1) * src_row + tight_row) : 0;
    if (!total_src || !m.contains(c.x[3], total_src)) return;

    const std::uint64_t dst_slice = tight_row * rows;
    HostBuffer staging;
    if (!staging.create(dst_slice * d)) return;
    const std::uint8_t* src_p = m.host(c.x[3]);
    auto* dst_p = static_cast<std::uint8_t*>(staging.data);
    if (src_row == tight_row && src_img == dst_slice) {
        std::memcpy(dst_p, src_p, dst_slice * d);
    } else {
        for (std::uint32_t z = 0; z < d; ++z)
            for (std::uint64_t y = 0; y < rows; ++y)
                std::memcpy(dst_p + z * dst_slice + y * tight_row, src_p + z * src_img + y * src_row, tight_row);
    }

    std::vector<ExecState::TempImage> tmp_one_shot;
    if (tp->res_scale_q > 4u && tp->desc.target == kTarget2D && !is_compressed(fmt) &&
        blit_supported(fmt, VK_FORMAT_FEATURE_BLIT_SRC_BIT) && blit_supported(fmt, VK_FORMAT_FEATURE_BLIT_DST_BIT)) {
        const VkImage tmp = create_temp_image_2d(fmt, w, h, d,
                                                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, tmp_one_shot);
        if (tmp) {
            const std::uint32_t phys_mw = std::max(1u, tp->vk_width >> base_mip);
            const std::uint32_t phys_mh = std::max(1u, tp->vk_height >> base_mip);
            const nvn::ScaledRect2D dst_sr =
                nvn::scale_region_2d(rg.x, rg.y, static_cast<std::int32_t>(w), static_cast<std::int32_t>(h), mip_w, mip_h,
                                     phys_mw, phys_mh);
            context().one_shot([&](VkCommandBuffer cb) {
                VkImageMemoryBarrier tb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                tb.srcAccessMask = 0;
                tb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                tb.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                tb.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                tb.srcQueueFamilyIndex = tb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                tb.image = tmp;
                tb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, d};
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                                     nullptr, 1, &tb);
                VkBufferImageCopy bic{};
                bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, d};
                bic.imageOffset = {0, 0, 0};
                bic.imageExtent = {w, h, 1};
                vkCmdCopyBufferToImage(cb, staging.buffer, tmp, VK_IMAGE_LAYOUT_GENERAL, 1, &bic);
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr,
                                     0, nullptr);
                if (dst_sr.x1 > dst_sr.x0 && dst_sr.y1 > dst_sr.y0) {
                    VkImageBlit bl{};
                    bl.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, d};
                    bl.srcOffsets[0] = {0, 0, 0};
                    bl.srcOffsets[1] = {static_cast<std::int32_t>(w), static_cast<std::int32_t>(h), 1};
                    bl.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, base_mip, target_layer, d};
                    bl.dstOffsets[0] = {dst_sr.x0, dst_sr.y0, 0};
                    bl.dstOffsets[1] = {dst_sr.x1, dst_sr.y1, 1};
                    const VkFilter flt = blit_supported(fmt, VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)
                                             ? VK_FILTER_LINEAR
                                             : VK_FILTER_NEAREST;
                    vkCmdBlitImage(cb, tmp, VK_IMAGE_LAYOUT_GENERAL, tp->image, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, flt);
                }
            });
            for (const auto& ti : tmp_one_shot) {
                if (ti.image) vkDestroyImage(context().device, ti.image, nullptr);
                if (ti.memory) vkFreeMemory(context().device, ti.memory, nullptr);
            }
            tp->contents = true;
            ++nvn::stats().texture_uploads;
            return;
        }
    }

    context().one_shot([&](VkCommandBuffer cb) {
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, base_mip, is3d ? 0u : target_layer, is3d ? 1u : d};
        bic.imageOffset = {rg.x, rg.y, is3d ? target_z : 0};
        bic.imageExtent = {w, h, is3d ? d : 1u};
        vkCmdCopyBufferToImage(cb, staging.buffer, tp->image, VK_IMAGE_LAYOUT_GENERAL, 1, &bic);
    });
    tp->contents = true;
    ++nvn::stats().texture_uploads;
}

VkSampler get_vk_sampler(const SamplerState& s, std::uint8_t aniso_override) {
    const SamplerCacheKey cache_key{s, aniso_override};
    if (const auto it = g_pipe.samplers.find(cache_key); it != g_pipe.samplers.end()) return it->second;
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.minFilter = (s.min_filter == 0 || s.min_filter == 2 || s.min_filter == 4) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
    si.magFilter = (s.mag_filter == 0) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
    if (s.min_filter <= 1) {
        si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        si.minLod = 0.f;
        si.maxLod = 0.25f;
    } else {
        si.mipmapMode = (s.min_filter == 2 || s.min_filter == 3) ? VK_SAMPLER_MIPMAP_MODE_NEAREST : VK_SAMPLER_MIPMAP_MODE_LINEAR;
        si.minLod = std::max(0.f, s.min_lod);
        si.maxLod = std::max(si.minLod, s.max_lod);
    }
    auto addr = [](std::uint32_t m) {
        switch (m) {
            case 1: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
            case 6: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
            case 3: return context().mirror_clamp_to_edge ? VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            case 0:
            case 2:
            case 4:
            case 5: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
            default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        }
    };
    si.addressModeU = addr(s.wrap[0]);
    si.addressModeV = addr(s.wrap[1]);
    si.addressModeW = addr(s.wrap[2]);
    const float max_bias = context().props.limits.maxSamplerLodBias;
    si.mipLodBias = std::clamp(s.lod_bias, -max_bias, max_bias);
    float eff_aniso = s.max_aniso;
    if (aniso_override > 1u &&
        nvn::should_override_anisotropy(s.min_filter, s.mag_filter, si.minLod, si.maxLod, s.compare_mode)) {
        eff_aniso = std::max(eff_aniso, static_cast<float>(aniso_override));
    }
    if (context().sampler_anisotropy && eff_aniso > 1.f) {
        si.anisotropyEnable = VK_TRUE;
        si.maxAnisotropy = std::min(eff_aniso, context().props.limits.maxSamplerAnisotropy);
    }
    si.compareEnable = VK_FALSE;  // shaders sample float depth with ALU comparison

    VkSamplerCustomBorderColorCreateInfoEXT cbci{VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
    cbci.format = VK_FORMAT_UNDEFINED;
    VkBorderColor preset_fallback = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    const bool uses_border = si.addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                             si.addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                             si.addressModeW == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    if (uses_border) {
        if (s.border_is_int) {
            const auto* u = s.border_ui;
            preset_fallback = (u[0] && u[1] && u[2] && u[3]) ? VK_BORDER_COLOR_INT_OPAQUE_WHITE
                              : u[3]                          ? VK_BORDER_COLOR_INT_OPAQUE_BLACK
                                                              : VK_BORDER_COLOR_INT_TRANSPARENT_BLACK;
            if (!u[0] && !u[1] && !u[2] && !u[3]) si.borderColor = VK_BORDER_COLOR_INT_TRANSPARENT_BLACK;
            else if (!u[0] && !u[1] && !u[2] && u[3] == 1) si.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
            else if (u[0] == 1 && u[1] == 1 && u[2] == 1 && u[3] == 1) si.borderColor = VK_BORDER_COLOR_INT_OPAQUE_WHITE;
            else if (context().custom_border_color) {
                std::memcpy(cbci.customBorderColor.uint32, u, sizeof(cbci.customBorderColor.uint32));
                si.borderColor = VK_BORDER_COLOR_INT_CUSTOM_EXT;
                si.pNext = &cbci;
            } else {
                si.borderColor = preset_fallback;
            }
        } else {
            const float* f = s.border_f;
            preset_fallback = (f[0] + f[1] + f[2] > 1.5f && f[3] > 0.5f) ? VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE
                              : (f[3] > 0.5f)                            ? VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK
                                                                         : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
            if (f[0] == 0.f && f[1] == 0.f && f[2] == 0.f && f[3] == 0.f) si.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
            else if (f[0] == 0.f && f[1] == 0.f && f[2] == 0.f && f[3] == 1.f) si.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
            else if (f[0] == 1.f && f[1] == 1.f && f[2] == 1.f && f[3] == 1.f) si.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
            else if (context().custom_border_color) {
                std::memcpy(cbci.customBorderColor.float32, f, sizeof(cbci.customBorderColor.float32));
                si.borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
                si.pNext = &cbci;
            } else {
                si.borderColor = preset_fallback;
            }
        }
    }

    VkSampler out = VK_NULL_HANDLE;
    if (vkCreateSampler(context().device, &si, nullptr, &out) != VK_SUCCESS) {
        if (si.pNext != nullptr) {
            si.pNext = nullptr;
            si.borderColor = preset_fallback;
            if (vkCreateSampler(context().device, &si, nullptr, &out) != VK_SUCCESS) return g_pipe.default_sampler;
        } else {
            return g_pipe.default_sampler;
        }
    }
    return g_pipe.samplers[cache_key] = out;
}

const ShaderModuleEntry* get_shader_module(GuestMemory& m, const ShaderKey& key, shader::Stage stage) {
    if (const auto it = g_pipe.shaders.find(key); it != g_pipe.shaders.end()) return &it->second;
    const auto ga = nvn::gpu_to_guest(key.va);
    if (!ga || !m.contains(*ga, shader::kNvnHeaderSize + shader::kSphSize + 32)) return nullptr;
    const std::size_t max_bytes = 0x40000;
    std::size_t avail = max_bytes;
    while (avail > 0x100 && !m.contains(*ga, avail)) avail /= 2;
    shader::TranslateOptions opt;
    opt.stage = stage;
    opt.int_inputs = key.int_inputs;
    opt.sint_inputs = key.sint_inputs;
    opt.uscaled_inputs = key.uscaled_inputs;
    opt.sscaled_inputs = key.sscaled_inputs;
    opt.force_outputs = key.force_outputs;
    opt.depth_minus_w = key.depth_minus_w;
    opt.write_point_size = key.write_point_size;
    opt.frag_coord_inv_scale = (key.frag_coord_scale_q > 4u) ? (4.0f / static_cast<float>(key.frag_coord_scale_q)) : 1.0f;
    std::vector<std::uint32_t> spv;
    shader::ShaderIO io;
    if (!shader::translate(m.host(*ga), avail, opt, spv, io)) return nullptr;
    static std::unordered_set<std::uint64_t> logged_va;
    if (logged_va.insert(key.va).second) {
        static std::size_t compiled_stages = 0;
        ++compiled_stages;
        if (const char* dump_dir = std::getenv("ARMSVR_NVN_DUMP_SPV"); dump_dir && dump_dir[0]) {
            std::error_code ec;
            std::filesystem::create_directories(dump_dir, ec);
            char name[512];
            std::snprintf(name, sizeof name, "%s/shader_%03zu_%s.spv", dump_dir, compiled_stages,
                          stage == shader::Stage::Vertex ? "vs" : "ps");
            if (FILE* f = std::fopen(name, "wb")) {
                std::fwrite(spv.data(), 4, spv.size(), f);
                std::fclose(f);
            }
        }
        if (io.unsupported) {
            std::string all_notes;
            for (const auto& n : io.notes) {
                if (!all_notes.empty()) all_notes += "; ";
                all_notes += n;
            }
            log("nvn: shader #%zu at gpu 0x%llx (%s) has %u unsupported ops (%u instr): %s", compiled_stages,
                static_cast<unsigned long long>(key.va), stage == shader::Stage::Vertex ? "VS" : "PS",
                io.unsupported, io.instructions, all_notes.c_str());
        } else if (compiled_stages > 10) {
            log("nvn: new shader #%zu at gpu 0x%llx (%s) compiled cleanly (%u instr, ubo 0x%x tex 0x%x)",
                compiled_stages, static_cast<unsigned long long>(key.va),
                stage == shader::Stage::Vertex ? "VS" : "PS", io.instructions, io.ubo_mask, io.tex_slots);
        }
    }
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = spv.size() * 4;
    ci.pCode = spv.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(context().device, &ci, nullptr, &mod) != VK_SUCCESS) return nullptr;
    return &g_pipe.shaders.emplace(key, ShaderModuleEntry{mod, std::move(io)}).first->second;
}

VkRect2D compute_scissor_rect(std::uint32_t logical_w, std::uint32_t logical_h, std::uint32_t phys_w, std::uint32_t phys_h) {
    if (!g_exec.has_scissor) return {{0, 0}, {phys_w, phys_h}};
    const nvn::ScissorRect r = nvn::scale_scissor_rect(g_exec.scissor[0], g_exec.scissor[1], g_exec.scissor[2], g_exec.scissor[3],
                                                       logical_w, logical_h, phys_w, phys_h, g_window_origin_mode == 0);
    return {{r.x, r.y}, {r.w, r.h}};
}

VkBlendFactor map_blend_factor(std::uint64_t f) {
    switch (f) {
        case 1: return VK_BLEND_FACTOR_ZERO;
        case 2: return VK_BLEND_FACTOR_ONE;
        case 3: return VK_BLEND_FACTOR_SRC_COLOR;
        case 4: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
        case 5: return VK_BLEND_FACTOR_SRC_ALPHA;
        case 6: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        case 7: return VK_BLEND_FACTOR_DST_ALPHA;
        case 8: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
        case 9: return VK_BLEND_FACTOR_DST_COLOR;
        case 10: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
        case 11: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
        case 16: return VK_BLEND_FACTOR_SRC_COLOR;              // SRC1 fallback (dualSrcBlend disabled)
        case 17: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
        case 18: return VK_BLEND_FACTOR_SRC_ALPHA;
        case 19: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        case 0x61: return VK_BLEND_FACTOR_CONSTANT_COLOR;
        case 0x62: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
        case 0x63: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
        case 0x64: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
        default: return VK_BLEND_FACTOR_ONE;
    }
}
VkBlendOp map_blend_op(std::uint64_t op) {
    switch (op) {
        case 2: return VK_BLEND_OP_SUBTRACT;
        case 3: return VK_BLEND_OP_REVERSE_SUBTRACT;
        case 4: return VK_BLEND_OP_MIN;
        case 5: return VK_BLEND_OP_MAX;
        default: return VK_BLEND_OP_ADD;
    }
}
VkCompareOp map_compare(std::uint64_t c) {
    switch (c) {
        case 1: return VK_COMPARE_OP_NEVER;
        case 2: return VK_COMPARE_OP_LESS;
        case 3: return VK_COMPARE_OP_EQUAL;
        case 4: return VK_COMPARE_OP_LESS_OR_EQUAL;
        case 5: return VK_COMPARE_OP_GREATER;
        case 6: return VK_COMPARE_OP_NOT_EQUAL;
        case 7: return VK_COMPARE_OP_GREATER_OR_EQUAL;
        default: return VK_COMPARE_OP_ALWAYS;
    }
}
VkStencilOp map_stencil_op(std::uint64_t op) {
    switch (op) {
        case 2: return VK_STENCIL_OP_ZERO;
        case 3: return VK_STENCIL_OP_REPLACE;
        case 4: return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
        case 5: return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
        case 6: return VK_STENCIL_OP_INVERT;
        case 7: return VK_STENCIL_OP_INCREMENT_AND_WRAP;
        case 8: return VK_STENCIL_OP_DECREMENT_AND_WRAP;
        default: return VK_STENCIL_OP_KEEP;
    }
}
VkPrimitiveTopology map_topology(std::uint64_t m) {
    switch (m) {
        case 0: return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
        case 1: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
        case 2:
        case 3: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
        case 5: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        case 6: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
        default: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    }
}
bool is_uint_format(std::uint32_t fmt) {
    return fmt == 3 || fmt == 8 || fmt == 0xB || fmt == 0xF || fmt == 0x14 || fmt == 0x17 || fmt == 0x1B || fmt == 0x20 ||
           fmt == 0x23 || fmt == 0x27 || fmt == 0x2C || fmt == 0x2F || fmt == 0x3E;
}
bool is_sint_format(std::uint32_t fmt) {
    return fmt == 4 || fmt == 9 || fmt == 0xC || fmt == 0x10 || fmt == 0x15 || fmt == 0x18 || fmt == 0x1C || fmt == 0x21 ||
           fmt == 0x24 || fmt == 0x28 || fmt == 0x2D || fmt == 0x30 || fmt == 0x6A;
}
bool has_vbo_feature(VkFormat f) {
    if (f == VK_FORMAT_UNDEFINED) return false;
    const std::uint32_t idx = static_cast<std::uint32_t>(f);
    if (idx < 256) {
        static std::array<std::int8_t, 256> flat = [] {
            std::array<std::int8_t, 256> a{};
            a.fill(-1);
            return a;
        }();
        if (flat[idx] < 0) {
            VkFormatProperties p;
            vkGetPhysicalDeviceFormatProperties(context().physical, f, &p);
            flat[idx] = (p.bufferFeatures & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT) != 0 ? 1 : 0;
        }
        return flat[idx] != 0;
    }
    static std::unordered_map<VkFormat, bool> cache;
    auto it = cache.find(f);
    if (it == cache.end()) {
        VkFormatProperties p;
        vkGetPhysicalDeviceFormatProperties(context().physical, f, &p);
        it = cache.emplace(f, (p.bufferFeatures & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT) != 0).first;
    }
    return it->second;
}
// Returns {resolved_vk_format, kind} where kind: 0 = float, 1 = uint, 2 = sint, 3 = uscaled->uint, 4 = sscaled->sint.
std::pair<VkFormat, int> resolve_vertex_attrib(std::uint32_t fmt, std::uint32_t off, std::uint32_t stride) {
    if (!fmt) return {VK_FORMAT_UNDEFINED, 0};
    const auto fits_4comp = [&](std::uint32_t comp_bytes) { return stride == 0 || off + 4 * comp_bytes <= stride; };

    struct ScaledMap { VkFormat int_vf, rgba_vf; std::uint32_t comp_bytes; bool is_signed; };
    auto scaled_fallback = [&](std::uint32_t nvn) -> std::optional<ScaledMap> {
        switch (nvn) {
            case 0x51: return ScaledMap{VK_FORMAT_R8_UINT, VK_FORMAT_UNDEFINED, 1, false};
            case 0x52: return ScaledMap{VK_FORMAT_R8_SINT, VK_FORMAT_UNDEFINED, 1, true};
            case 0x53: return ScaledMap{VK_FORMAT_R16_UINT, VK_FORMAT_UNDEFINED, 2, false};
            case 0x54: return ScaledMap{VK_FORMAT_R16_SINT, VK_FORMAT_UNDEFINED, 2, true};
            case 0x55: return ScaledMap{VK_FORMAT_R32_UINT, VK_FORMAT_UNDEFINED, 4, false};
            case 0x56: return ScaledMap{VK_FORMAT_R32_SINT, VK_FORMAT_UNDEFINED, 4, true};
            case 0x57: return ScaledMap{VK_FORMAT_R8G8_UINT, VK_FORMAT_UNDEFINED, 1, false};
            case 0x58: return ScaledMap{VK_FORMAT_R8G8_SINT, VK_FORMAT_UNDEFINED, 1, true};
            case 0x59: return ScaledMap{VK_FORMAT_R16G16_UINT, VK_FORMAT_UNDEFINED, 2, false};
            case 0x5A: return ScaledMap{VK_FORMAT_R16G16_SINT, VK_FORMAT_UNDEFINED, 2, true};
            case 0x5B: return ScaledMap{VK_FORMAT_R32G32_UINT, VK_FORMAT_UNDEFINED, 4, false};
            case 0x5C: return ScaledMap{VK_FORMAT_R32G32_SINT, VK_FORMAT_UNDEFINED, 4, true};
            case 0x5D: return ScaledMap{VK_FORMAT_R8G8B8_UINT, VK_FORMAT_R8G8B8A8_UINT, 1, false};
            case 0x5E: return ScaledMap{VK_FORMAT_R8G8B8_SINT, VK_FORMAT_R8G8B8A8_SINT, 1, true};
            case 0x5F: return ScaledMap{VK_FORMAT_R16G16B16_UINT, VK_FORMAT_R16G16B16A16_UINT, 2, false};
            case 0x60: return ScaledMap{VK_FORMAT_R16G16B16_SINT, VK_FORMAT_R16G16B16A16_SINT, 2, true};
            case 0x61: return ScaledMap{VK_FORMAT_R32G32B32_UINT, VK_FORMAT_UNDEFINED, 4, false};
            case 0x62: return ScaledMap{VK_FORMAT_R32G32B32_SINT, VK_FORMAT_UNDEFINED, 4, true};
            case 0x63: return ScaledMap{VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_UNDEFINED, 1, false};
            case 0x64: return ScaledMap{VK_FORMAT_R8G8B8A8_SINT, VK_FORMAT_UNDEFINED, 1, true};
            case 0x65: return ScaledMap{VK_FORMAT_R16G16B16A16_UINT, VK_FORMAT_UNDEFINED, 2, false};
            case 0x66: return ScaledMap{VK_FORMAT_R16G16B16A16_SINT, VK_FORMAT_UNDEFINED, 2, true};
            case 0x67: return ScaledMap{VK_FORMAT_R32G32B32A32_UINT, VK_FORMAT_UNDEFINED, 4, false};
            case 0x68: return ScaledMap{VK_FORMAT_R32G32B32A32_SINT, VK_FORMAT_UNDEFINED, 4, true};
            case 0x6B: return ScaledMap{VK_FORMAT_A2B10G10R10_UINT_PACK32, VK_FORMAT_UNDEFINED, 1, false};
            case 0x6C: return ScaledMap{VK_FORMAT_A2B10G10R10_SINT_PACK32, VK_FORMAT_UNDEFINED, 1, true};
            default: return std::nullopt;
        }
    };

    VkFormat vf = vk_format(fmt);
    if (const auto sc = scaled_fallback(fmt)) {
        if (has_vbo_feature(vf)) return {vf, 0};
        VkFormat ivf = sc->int_vf;
        if (!has_vbo_feature(ivf) && sc->rgba_vf != VK_FORMAT_UNDEFINED && fits_4comp(sc->comp_bytes)) ivf = sc->rgba_vf;
        if (!has_vbo_feature(ivf)) return {VK_FORMAT_UNDEFINED, 0};
        return {ivf, sc->is_signed ? 4 : 3};
    }

    if (!has_vbo_feature(vf)) {
        if (fmt >= 0x19 && fmt <= 0x21) {
            const std::uint32_t cb = fmt <= 0x1C ? 1u : 2u;
            if (fits_4comp(cb)) vf = vk_format(fmt + 0x0C);
        }
        if (!has_vbo_feature(vf)) return {VK_FORMAT_UNDEFINED, 0};
    }
    if (is_uint_format(fmt)) return {vf, 1};
    if (is_sint_format(fmt)) return {vf, 2};
    return {vf, 0};
}


constexpr VkPipelineStageFlags kGraphicsAndTransferStages =
    VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
    VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
constexpr VkAccessFlags kGraphicsAndTransferAccess =
    VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;

void emit_memory_barrier(VkCommandBuffer cb, VkPipelineStageFlags src_stage, VkAccessFlags src_access,
                         VkPipelineStageFlags dst_stage, VkAccessFlags dst_access) {
    VkMemoryBarrier bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    bar.srcAccessMask = src_access;
    bar.dstAccessMask = dst_access;
    vkCmdPipelineBarrier(cb, src_stage, dst_stage, 0, 1, &bar, 0, nullptr, 0, nullptr);
}

void emit_render_barrier(VkCommandBuffer cb) {
    emit_memory_barrier(
        cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        kGraphicsAndTransferStages, kGraphicsAndTransferAccess);
}

void end_rendering_if_active(VkCommandBuffer cb) {
    if (!g_exec.in_rendering) return;
    vkCmdEndRendering(cb);
    emit_render_barrier(cb);
    g_exec.in_rendering = false;
    std::fill(std::begin(g_exec.active_color_tex), std::end(g_exec.active_color_tex), nullptr);
    std::fill(std::begin(g_exec.active_color_views), std::end(g_exec.active_color_views), VK_NULL_HANDLE);
    g_exec.active_depth_tex = nullptr;
    g_exec.active_depth_view = VK_NULL_HANDLE;
}

void emit_pre_transfer_barrier(VkCommandBuffer cb, VkAccessFlags dst_access) {
    emit_memory_barrier(
        cb,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
            VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
            VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, dst_access);
}

void emit_post_transfer_barrier(VkCommandBuffer cb) {
    emit_memory_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                        kGraphicsAndTransferStages, kGraphicsAndTransferAccess);
}

struct ResolvedProgram {
    std::uint64_t gen = 0;
    std::uint64_t vs_va = 0, ps_va = 0;
    std::uint64_t c1_va[2]{}, c1_size[2]{};
    std::uint32_t ps_inputs = 0;
    bool ps_reads_frag_coord = false;
    bool valid = false;
};
std::unordered_map<GuestAddr, ResolvedProgram> g_resolved_programs;

const ResolvedProgram* resolve_program(GuestMemory& m, GuestAddr prog_addr) {
    if (!prog_addr) return nullptr;
    const std::uint64_t gen = nvn::program_generation();
    if (g_exec.cached_prog_addr == prog_addr && g_exec.cached_prog_gen == gen && g_exec.cached_prog)
        return g_exec.cached_prog->valid ? g_exec.cached_prog : nullptr;

    auto& rp = g_resolved_programs[prog_addr];
    if (rp.gen != gen) {
        rp = {};
        rp.gen = gen;
        if (const auto* stages = nvn::program_stages_ptr(prog_addr)) {
            std::uint64_t stage_ctrl[2]{};
            for (const auto& s : *stages) {
                const auto ga = nvn::gpu_to_guest(s.data_va);
                if (!ga || !m.contains(*ga, shader::kNvnHeaderSize + 4)) continue;
                const std::uint32_t sph0 = m.read<std::uint32_t>(*ga + shader::kNvnHeaderSize);
                if ((sph0 & 0x1F) == 1) rp.vs_va = s.data_va, stage_ctrl[0] = s.control;
                else if ((sph0 & 0x1F) == 2) rp.ps_va = s.data_va, stage_ctrl[1] = s.control;
            }
            if (rp.vs_va && rp.ps_va) {
                const auto ps_ga = nvn::gpu_to_guest(rp.ps_va);
                if (ps_ga && m.contains(*ps_ga, shader::kNvnHeaderSize + shader::kSphSize + 32)) {
                    std::size_t ps_avail = 0x40000;
                    while (ps_avail > 0x100 && !m.contains(*ps_ga, ps_avail)) ps_avail /= 2;
                    const shader::ShaderIO ps_scan = shader::scan(m.host(*ps_ga), ps_avail, shader::Stage::Fragment);
                    rp.ps_inputs = ps_scan.inputs;
                    rp.ps_reads_frag_coord = ps_scan.reads_frag_coord;
                    const std::uint64_t sva[2] = {rp.vs_va, rp.ps_va};
                    for (int st = 0; st < 2; ++st) {
                        if (stage_ctrl[st] && m.contains(stage_ctrl[st], 0x708) &&
                            m.read<std::uint32_t>(stage_ctrl[st]) == 0x98761234u) {
                            const std::uint32_t csize = m.read<std::uint32_t>(stage_ctrl[st] + 0x6fc);
                            const std::uint32_t coff = m.read<std::uint32_t>(stage_ctrl[st] + 0x700);
                            const std::uint32_t tot = m.read<std::uint32_t>(stage_ctrl[st] + 0x704);
                            if (csize > 0 && coff < tot) {
                                rp.c1_va[st] = sva[st] + coff;
                                rp.c1_size[st] = std::max<std::uint64_t>(csize, tot - coff);
                            }
                        }
                    }
                    rp.valid = true;
                }
            }
        }
    }
    if (g_exec.cached_prog_gen != gen) g_exec.pipeline_dirty = true;
    g_exec.cached_prog_addr = prog_addr;
    g_exec.cached_prog_gen = gen;
    g_exec.cached_prog = &rp;
    return rp.valid ? &rp : nullptr;
}

template <class T> bool vec_equal(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

void draw_real(GuestContext& c, GuestMemory& m, VkCommandBuffer cb, const Command& cmd) {
    ensure_pipe_infra(c);
    if (!g_exec.program) return;

    if (g_exec.rt_dirty) {
        std::uint32_t rt_w = 0, rt_h = 0, log_w = 0, log_h = 0;
        VkFormat new_color_fmts[8] = {};
        for (std::uint32_t i = 0; i < g_exec.color_count; ++i) {
            Texture* t = g_exec.color_tex[i] ? g_exec.color_tex[i].get() : texture_ptr(g_exec.colors[i]);
            g_exec.resolved_rts[i] = t;
            g_exec.resolved_rt_views[i] = VK_NULL_HANDLE;
            if (t) {
                std::uint32_t mw = 0, mh = 0, lmw = 0, lmh = 0;
                const VkImageView v = ensure_rt_view(c, *t, &g_exec.color_views[i], &mw, &mh, &new_color_fmts[i], &lmw, &lmh);
                if (v) {
                    g_exec.resolved_rt_views[i] = v;
                    rt_w = rt_w ? std::min(rt_w, mw) : mw;
                    rt_h = rt_h ? std::min(rt_h, mh) : mh;
                    log_w = log_w ? std::min(log_w, lmw) : lmw;
                    log_h = log_h ? std::min(log_h, lmh) : lmh;
                } else {
                    g_exec.resolved_rts[i] = nullptr;
                    new_color_fmts[i] = VK_FORMAT_UNDEFINED;
                }
            }
            if (new_color_fmts[i] != g_exec.resolved_color_fmts[i]) {
                g_exec.resolved_color_fmts[i] = new_color_fmts[i];
                g_exec.pipeline_dirty = true;
            }
        }
        for (std::uint32_t i = g_exec.color_count; i < 8; ++i) {
            g_exec.resolved_rts[i] = nullptr;
            g_exec.resolved_rt_views[i] = VK_NULL_HANDLE;
            if (g_exec.resolved_color_fmts[i] != VK_FORMAT_UNDEFINED) {
                g_exec.resolved_color_fmts[i] = VK_FORMAT_UNDEFINED;
                g_exec.pipeline_dirty = true;
            }
        }
        if (g_exec.resolved_color_count != g_exec.color_count) {
            g_exec.resolved_color_count = g_exec.color_count;
            g_exec.pipeline_dirty = true;
        }
        Texture* dt = g_exec.depth_tex ? g_exec.depth_tex.get() : texture_ptr(g_exec.depth);
        VkFormat new_depth_fmt = VK_FORMAT_UNDEFINED;
        VkImageView dv = VK_NULL_HANDLE;
        if (dt) {
            std::uint32_t mw = 0, mh = 0, lmw = 0, lmh = 0;
            dv = ensure_rt_view(c, *dt, &g_exec.depth_view, &mw, &mh, &new_depth_fmt, &lmw, &lmh);
            if (dv) {
                rt_w = rt_w ? std::min(rt_w, mw) : mw;
                rt_h = rt_h ? std::min(rt_h, mh) : mh;
                log_w = log_w ? std::min(log_w, lmw) : lmw;
                log_h = log_h ? std::min(log_h, lmh) : lmh;
            } else {
                dt = nullptr;
                new_depth_fmt = VK_FORMAT_UNDEFINED;
            }
        }
        g_exec.resolved_depth_t = dt;
        g_exec.resolved_depth_view = dv;
        if (new_depth_fmt != g_exec.resolved_depth_fmt) {
            g_exec.resolved_depth_fmt = new_depth_fmt;
            g_exec.pipeline_dirty = true;
        }
        g_exec.resolved_rt_w = rt_w;
        g_exec.resolved_rt_h = rt_h;
        g_exec.resolved_logical_w = log_w;
        g_exec.resolved_logical_h = log_h;
        g_exec.rt_dirty = false;
    }
    const std::uint32_t rt_w = g_exec.resolved_rt_w, rt_h = g_exec.resolved_rt_h;
    const std::uint32_t logical_w = g_exec.resolved_logical_w, logical_h = g_exec.resolved_logical_h;
    if (!rt_w || !rt_h || !logical_w || !logical_h) return;

    Texture* const* rts = g_exec.resolved_rts;
    const VkImageView* rt_views_vk = g_exec.resolved_rt_views;
    const VkFormat* color_fmts = g_exec.resolved_color_fmts;
    Texture* depth_t = g_exec.resolved_depth_t;
    const VkImageView depth_view_vk = g_exec.resolved_depth_view;
    const VkFormat depth_fmt = g_exec.resolved_depth_fmt;

    // Floating OpenXR VR HUD capture: during FirstPerson6Dof stereo rendering, redirect 2D UI layers
    // (including Layer_3D step 13 eui layouts such as PlayerGauge3DDisplay / enemy health bar) targeting
    // either the primary window texture or Display0's screen-sized composite RenderBuffer into a
    // transparent RGBA8 surface on Eye 0 (submitted as a comfortable 2.4 m OpenXR Quad layer) and skip
    // them on Eye 1 so both stereo eyes stay pure 3D. Smaller offscreen UI textures stay untouched.
    Texture* hud_rts[8]{};
    VkImageView hud_rt_views[8]{};
    VkFormat hud_color_fmts[8]{};
    // Explicit per-command layer kind (e.g. kind=2 from Layer_3D step 13 eui layouts) takes precedence
    // over the enclosing DisplayList's vr_3d_depth so in-layer 2D UI routes cleanly to g_vr_hud_tex.
    const bool in_hud_layer = (cmd.vr_layer_kind == 2u) || (cmd.vr_layer_kind == 0u && g_exec.vr_hud_depth > 0);
    const bool in_3d_layer = (cmd.vr_layer_kind == 1u) || (cmd.vr_layer_kind == 0u && g_exec.vr_3d_depth > 0);
    const bool hud_cap_on = g_vr_hud_capture_enabled.load(std::memory_order_relaxed);
    bool is_vr_hud_draw = false;
    if (hud_cap_on && in_hud_layer && !in_3d_layer && g_exec.color_count == 1u && rts[0]) {
        if (rts[0]->is_window_tex) {
            is_vr_hud_draw = true;
        } else if (rts[0]->desc.target == kTarget2D && rts[0]->res_scale_q == g_active_res_scale_q &&
                   logical_w >= 960u && logical_h >= 540u &&
                   ((logical_w == g_primary_crop_log_w && logical_h == g_primary_crop_log_h) ||
                    (logical_w == g_primary_win_log_w && logical_h == g_primary_win_log_h))) {
            is_vr_hud_draw = true;
        }
    }
    if (is_vr_hud_draw) {
        if (g_vr_hud_capture_eye.load(std::memory_order_relaxed) != 0) return;
        const bool orig_is_srgb =
            (color_fmts[0] == VK_FORMAT_R8G8B8A8_SRGB || color_fmts[0] == VK_FORMAT_B8G8R8A8_SRGB ||
             color_fmts[0] == VK_FORMAT_R16G16B16A16_SFLOAT || color_fmts[0] == VK_FORMAT_B10G11R11_UFLOAT_PACK32);
        auto ensure_hud_rt = [&]() -> bool {
            if (g_vr_hud_tex.image && g_vr_hud_view && g_vr_hud_srgb_view && g_vr_hud_tex.vk_width == rt_w &&
                g_vr_hud_tex.vk_height == rt_h)
                return true;
            // Never destroy/recreate the HUD surface mid-frame if earlier HUD draws already rendered into it.
            if (g_vr_hud_has_draws && g_vr_hud_tex.image && g_vr_hud_view && g_vr_hud_srgb_view) return false;
            auto reset_hud_fields = [&]() {
                g_vr_hud_tex.image = VK_NULL_HANDLE;
                g_vr_hud_tex.memory = VK_NULL_HANDLE;
                g_vr_hud_tex.vk_width = 0;
                g_vr_hud_tex.vk_height = 0;
                g_vr_hud_tex.layout = VK_IMAGE_LAYOUT_UNDEFINED;
                g_vr_hud_view = VK_NULL_HANDLE;
                g_vr_hud_srgb_view = VK_NULL_HANDLE;
            };
            auto& vc = context();
            if (g_vr_hud_tex.image || g_vr_hud_tex.memory || g_vr_hud_view || g_vr_hud_srgb_view) {
                std::vector<VkImageView> old_views;
                if (g_vr_hud_view) old_views.push_back(g_vr_hud_view);
                if (g_vr_hud_srgb_view) old_views.push_back(g_vr_hud_srgb_view);
                retire_vulkan_resources(g_vr_hud_tex.image, VK_NULL_HANDLE, g_vr_hud_tex.memory, std::move(old_views));
                reset_hud_fields();
            }
            VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ii.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            ii.imageType = VK_IMAGE_TYPE_2D;
            ii.format = VK_FORMAT_R8G8B8A8_UNORM;
            ii.extent = {rt_w, rt_h, 1};
            ii.mipLevels = 1;
            ii.arrayLayers = 1;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_OPTIMAL;
            ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (vkCreateImage(vc.device, &ii, nullptr, &g_vr_hud_tex.image) != VK_SUCCESS) return false;
            VkMemoryRequirements req{};
            vkGetImageMemoryRequirements(vc.device, g_vr_hud_tex.image, &req);
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize = req.size;
            ai.memoryTypeIndex = vc.memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (ai.memoryTypeIndex == UINT32_MAX ||
                vkAllocateMemory(vc.device, &ai, nullptr, &g_vr_hud_tex.memory) != VK_SUCCESS ||
                vkBindImageMemory(vc.device, g_vr_hud_tex.image, g_vr_hud_tex.memory, 0) != VK_SUCCESS) {
                vkDestroyImage(vc.device, g_vr_hud_tex.image, nullptr);
                if (g_vr_hud_tex.memory) vkFreeMemory(vc.device, g_vr_hud_tex.memory, nullptr);
                reset_hud_fields();
                return false;
            }
            VkImageViewCreateInfo iv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            iv.image = g_vr_hud_tex.image;
            iv.viewType = VK_IMAGE_VIEW_TYPE_2D;
            iv.format = VK_FORMAT_R8G8B8A8_UNORM;
            iv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            if (vkCreateImageView(vc.device, &iv, nullptr, &g_vr_hud_view) != VK_SUCCESS) {
                vkDestroyImage(vc.device, g_vr_hud_tex.image, nullptr);
                vkFreeMemory(vc.device, g_vr_hud_tex.memory, nullptr);
                reset_hud_fields();
                return false;
            }
            iv.format = VK_FORMAT_R8G8B8A8_SRGB;
            if (vkCreateImageView(vc.device, &iv, nullptr, &g_vr_hud_srgb_view) != VK_SUCCESS) {
                vkDestroyImageView(vc.device, g_vr_hud_view, nullptr);
                vkDestroyImage(vc.device, g_vr_hud_tex.image, nullptr);
                vkFreeMemory(vc.device, g_vr_hud_tex.memory, nullptr);
                reset_hud_fields();
                return false;
            }
            g_vr_hud_tex.vk_width = rt_w;
            g_vr_hud_tex.vk_height = rt_h;
            g_vr_hud_tex.vk_levels = 1;
            g_vr_hud_tex.vk_layers = 1;
            g_vr_hud_tex.desc.width = logical_w;
            g_vr_hud_tex.desc.height = logical_h;
            g_vr_hud_tex.desc.format = 0x25;  // RGBA8_UNORM
            g_vr_hud_tex.desc.target = kTarget2D;
            g_vr_hud_tex.layout = VK_IMAGE_LAYOUT_GENERAL;
            end_rendering_if_active(cb);
            VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            bar.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bar.image = g_vr_hud_tex.image;
            bar.subresourceRange = whole(VK_IMAGE_ASPECT_COLOR_BIT);
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr,
                                 0, nullptr, 1, &bar);
            g_vr_hud_cleared = false;
            static std::uint32_t hud_allocs = 0;
            ++hud_allocs;
            if (hud_allocs <= 8u) {
                log("nvn: VR HUD surface allocated #%u (%ux%u, logical %ux%u)", hud_allocs, rt_w, rt_h, logical_w,
                    logical_h);
            }
            return true;
        };
        if (ensure_hud_rt()) {
            if (!g_vr_hud_cleared) {
                end_rendering_if_active(cb);
                const VkImageSubresourceRange r = whole(VK_IMAGE_ASPECT_COLOR_BIT);
                const VkClearColorValue zero{};
                emit_pre_transfer_barrier(cb, VK_ACCESS_TRANSFER_WRITE_BIT);
                vkCmdClearColorImage(cb, g_vr_hud_tex.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &r);
                emit_post_transfer_barrier(cb);
                g_vr_hud_cleared = true;
            }
            g_vr_hud_from_window_tex = g_vr_hud_from_window_tex || rts[0]->is_window_tex;
            g_vr_hud_has_draws = true;
            hud_rts[0] = &g_vr_hud_tex;
            hud_rt_views[0] = orig_is_srgb ? g_vr_hud_srgb_view : g_vr_hud_view;
            hud_color_fmts[0] = orig_is_srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
            rts = hud_rts;
            rt_views_vk = hud_rt_views;
            color_fmts = hud_color_fmts;
            static bool logged_hud_cap = false;
            if (!logged_hud_cap) {
                logged_hud_cap = true;
                log("nvn: VR floating HUD quad capture active (%ux%u, logical %ux%u, from_win=%d, srgb=%d)", rt_w, rt_h,
                    logical_w, logical_h, g_vr_hud_from_window_tex ? 1 : 0, orig_is_srgb ? 1 : 0);
            }
            if (cmd.vr_layer_kind == 2u && g_exec.vr_3d_depth > 0) {
                static bool logged_3d_ui_cap = false;
                if (!logged_3d_ui_cap) {
                    logged_3d_ui_cap = true;
                    log("nvn: VR Layer_3D eui HUD capture active (%ux%u, orig_fmt=%d, srgb=%d)", rt_w, rt_h,
                        static_cast<int>(g_exec.resolved_color_fmts[0]), orig_is_srgb ? 1 : 0);
                }
            }
        } else {
            is_vr_hud_draw = false;
        }
    }

    const VkPrimitiveTopology topo = map_topology(cmd.x[0]);
    const std::uint64_t prog_gen = nvn::program_generation();
    if (prog_gen != g_exec.cached_prog_gen) g_exec.pipeline_dirty = true;

    const float scale_x = static_cast<float>(rt_w) / static_cast<float>(logical_w);
    const float scale_y = static_cast<float>(rt_h) / static_cast<float>(logical_h);
    const std::uint8_t cur_fc_scale_q =
        (rt_w != logical_w || rt_h != logical_h)
            ? static_cast<std::uint8_t>(std::clamp<int>(static_cast<int>(std::lround(scale_x * 4.0f)), 4, 16))
            : 4u;
    const bool fc_scale_changed =
        (g_exec.cached_prog && g_exec.cached_prog->ps_reads_frag_coord &&
         cur_fc_scale_q != g_exec.cached_frag_coord_scale_q);

    const ResolvedProgram* prog = nullptr;
    const ShaderModuleEntry* vs = nullptr;
    const ShaderModuleEntry* ps = nullptr;
    VkPipeline pipe = VK_NULL_HANDLE;
    std::uint32_t num_vbinds = 0;
    std::int32_t dummy_vbo_slot = -1;

    if (!g_exec.pipeline_dirty && !fc_scale_changed && g_exec.cached_vr_hud_alpha == is_vr_hud_draw &&
        topo == g_exec.cached_topo && g_exec.cached_pipe != VK_NULL_HANDLE && g_exec.program == g_exec.cached_prog_addr &&
        prog_gen == g_exec.cached_prog_gen) {
        prog = g_exec.cached_prog;
        vs = g_exec.cached_vs;
        ps = g_exec.cached_ps;
        pipe = g_exec.cached_pipe;
        num_vbinds = g_exec.cached_num_vbinds;
        dummy_vbo_slot = g_exec.cached_dummy_vbo_slot;
    } else {
        prog = resolve_program(m, g_exec.program);
        if (!prog) return;

        if (g_exec.vertex_layout_dirty) {
            g_exec.base_num_vbinds = 0;
            g_exec.base_num_vattrs = 0;
            g_exec.base_int_inputs = 0;
            g_exec.base_sint_inputs = 0;
            g_exec.base_uscaled_inputs = 0;
            g_exec.base_sscaled_inputs = 0;
            g_exec.base_bound_locs = 0;
            g_exec.base_used_streams = 0;
            const std::size_t nstreams = std::min<std::size_t>(g_exec.vertex_streams.size(), 16);
            for (std::size_t s = 0; s < nstreams; ++s) {
                const auto& st = g_exec.vertex_streams[s];
                g_exec.base_vbinds[g_exec.base_num_vbinds++] = {
                    static_cast<std::uint32_t>(s), st.stride,
                    st.divisor ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX};
            }
            const std::size_t nattrs = std::min<std::size_t>(g_exec.vertex_attribs.size(), 32);
            for (std::size_t a = 0; a < nattrs; ++a) {
                const auto& va = g_exec.vertex_attribs[a];
                if (va.stream >= g_exec.base_num_vbinds) continue;
                const auto [vf, kind] = resolve_vertex_attrib(va.format, va.offset, g_exec.base_vbinds[va.stream].stride);
                if (vf == VK_FORMAT_UNDEFINED) continue;
                if (kind == 1) g_exec.base_int_inputs |= 1u << a;
                else if (kind == 2) g_exec.base_sint_inputs |= 1u << a;
                else if (kind == 3) g_exec.base_uscaled_inputs |= 1u << a;
                else if (kind == 4) g_exec.base_sscaled_inputs |= 1u << a;
                g_exec.base_bound_locs |= 1u << a;
                g_exec.base_used_streams |= 1u << va.stream;
                g_exec.base_vattrs[g_exec.base_num_vattrs++] = {static_cast<std::uint32_t>(a), va.stream, vf, va.offset};
            }
            g_exec.vertex_layout_dirty = false;
        }

        const bool depth_minus_w = (g_depth_mode == 0);
        const bool write_point_size = (topo == VK_PRIMITIVE_TOPOLOGY_POINT_LIST);
        const std::uint8_t ps_fc_scale = prog->ps_reads_frag_coord ? cur_fc_scale_q : 4u;
        vs = get_shader_module(
            m,
            {prog->vs_va, g_exec.base_int_inputs, g_exec.base_sint_inputs, g_exec.base_uscaled_inputs,
             g_exec.base_sscaled_inputs, prog->ps_inputs, depth_minus_w, write_point_size, 4u},
            shader::Stage::Vertex);
        ps = get_shader_module(m, {prog->ps_va, 0, 0, 0, 0, 0, false, false, ps_fc_scale}, shader::Stage::Fragment);
        if (!vs || !ps) return;

        PipelineKey key{};
        key.vs_mod = vs->mod;
        key.ps_mod = ps->mod;
        key.topo = static_cast<std::uint32_t>(topo);
        key.color_count = g_exec.color_count;
        key.depth_fmt = static_cast<std::uint32_t>(depth_fmt);
        key.vr_hud_alpha = is_vr_hud_draw ? 1 : 0;

        key.num_vbinds = static_cast<std::uint8_t>(g_exec.base_num_vbinds);
        for (std::uint32_t i = 0; i < g_exec.base_num_vbinds; ++i) key.vbinds[i] = g_exec.base_vbinds[i];
        key.num_vattrs = static_cast<std::uint8_t>(g_exec.base_num_vattrs);
        for (std::uint32_t i = 0; i < g_exec.base_num_vattrs; ++i) key.vattrs[i] = g_exec.base_vattrs[i];

        const std::uint32_t missing_locs = vs->io.inputs & ~g_exec.base_bound_locs;
        if (missing_locs) {
            for (std::uint32_t s = 0; s < key.num_vbinds; ++s) {
                if (!(g_exec.base_used_streams >> s & 1u)) {
                    key.vbinds[s] = {s, 0, VK_VERTEX_INPUT_RATE_VERTEX};
                    dummy_vbo_slot = static_cast<std::int32_t>(s);
                    break;
                }
            }
            if (dummy_vbo_slot < 0 &&
                key.num_vbinds < std::min<std::uint32_t>(32u, context().props.limits.maxVertexInputBindings)) {
                dummy_vbo_slot = static_cast<std::int32_t>(key.num_vbinds);
                key.vbinds[key.num_vbinds++] = {static_cast<std::uint32_t>(dummy_vbo_slot), 0, VK_VERTEX_INPUT_RATE_VERTEX};
            }
            if (dummy_vbo_slot >= 0) {
                for (std::uint32_t m_bits = missing_locs; m_bits && key.num_vattrs < 32; m_bits &= m_bits - 1) {
                    const std::uint32_t loc = static_cast<std::uint32_t>(std::countr_zero(m_bits));
                    const VkFormat df = ((g_exec.base_int_inputs | g_exec.base_uscaled_inputs) >> loc & 1)
                                            ? VK_FORMAT_R32G32B32A32_UINT
                                        : ((g_exec.base_sint_inputs | g_exec.base_sscaled_inputs) >> loc & 1)
                                            ? VK_FORMAT_R32G32B32A32_SINT
                                            : VK_FORMAT_R32G32B32A32_SFLOAT;
                    key.vattrs[key.num_vattrs++] = {loc, static_cast<std::uint32_t>(dummy_vbo_slot), df, 0};
                }
            }
        }

        static constexpr nvn::ParsedBlend kDefBlend{};
        static constexpr nvn::ParsedColor kDefColor{};
        static constexpr nvn::ParsedChannelMask kDefMask{};
        static constexpr nvn::ParsedDepthStencil kDefDs{};
        static constexpr nvn::ParsedPolygon kDefPoly{};
        const auto& poly = g_exec.polygon_state ? g_exec.polygon_state->polygon : kDefPoly;
        const auto& dss = g_exec.depth_stencil_state ? g_exec.depth_stencil_state->depth_stencil : kDefDs;
        const auto& cs = g_exec.color_state ? g_exec.color_state->color : kDefColor;
        const auto& cms = g_exec.channel_mask_state ? g_exec.channel_mask_state->channel_mask : kDefMask;

        key.cull_mode = static_cast<std::uint8_t>(
            poly.cull_face == 1 ? VK_CULL_MODE_FRONT_BIT : poly.cull_face == 2 ? VK_CULL_MODE_BACK_BIT
            : poly.cull_face == 3 ? VK_CULL_MODE_FRONT_AND_BACK : VK_CULL_MODE_NONE);
        key.front_face = static_cast<std::uint8_t>(poly.front_face == 0 ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE);
        key.depth_bias_enable = (poly.poly_offset_enables & 4u) ? 1 : 0;

        if (depth_fmt != VK_FORMAT_UNDEFINED) {
            const VkImageAspectFlags dasp = aspect_of(depth_fmt);
            if ((dasp & VK_IMAGE_ASPECT_DEPTH_BIT) && !is_vr_hud_draw) {
                key.depth_test = dss.depth_test ? 1 : 0;
                key.depth_write = (key.depth_test && dss.depth_write) ? 1 : 0;
                key.depth_compare = static_cast<std::uint8_t>(map_compare(dss.depth_func));
            }
            if (dasp & VK_IMAGE_ASPECT_STENCIL_BIT) {
                key.stencil_test = dss.stencil_test ? 1 : 0;
                if (key.stencil_test) {
                    key.front_fail = static_cast<std::uint8_t>(map_stencil_op(dss.front_fail));
                    key.front_dfail = static_cast<std::uint8_t>(map_stencil_op(dss.front_dfail));
                    key.front_pass = static_cast<std::uint8_t>(map_stencil_op(dss.front_pass));
                    key.front_cmp = static_cast<std::uint8_t>(map_compare(dss.front_func));
                    key.back_fail = static_cast<std::uint8_t>(map_stencil_op(dss.back_fail));
                    key.back_dfail = static_cast<std::uint8_t>(map_stencil_op(dss.back_dfail));
                    key.back_pass = static_cast<std::uint8_t>(map_stencil_op(dss.back_pass));
                    key.back_cmp = static_cast<std::uint8_t>(map_compare(dss.back_func));
                }
            }
        }

        for (std::uint32_t i = 0; i < g_exec.color_count; ++i) {
            key.color_fmts[i] = static_cast<std::uint32_t>(color_fmts[i]);
            if (color_fmts[i] == VK_FORMAT_UNDEFINED) {
                key.att[i] = {0, 0, 0, 0, 0, 0, 0, 0};
                continue;
            }
            AttBlendKey& ab = key.att[i];
            ab.color_write_mask = cms.write_mask[i];
            ab.blend_enable = (cs.blend_enable_mask >> i) & 1u;
            if (ab.blend_enable) {
                const auto& bs = g_exec.blend_states[i] ? g_exec.blend_states[i]->blend : kDefBlend;
                ab.src_color = static_cast<std::uint8_t>(map_blend_factor(bs.src_c));
                ab.dst_color = static_cast<std::uint8_t>(map_blend_factor(bs.dst_c));
                ab.color_op = static_cast<std::uint8_t>(map_blend_op(bs.op_c));
                ab.src_alpha = static_cast<std::uint8_t>(map_blend_factor(bs.src_a));
                ab.dst_alpha = static_cast<std::uint8_t>(map_blend_factor(bs.dst_a));
                ab.alpha_op = static_cast<std::uint8_t>(map_blend_op(bs.op_a));
            }
            if (is_vr_hud_draw && i == 0) {
                // Accumulate exact Porter-Duff OVER premultiplied coverage alpha into g_vr_hud_tex
                // (standard screen UI passes often leave srcAlpha=ZERO, dstAlpha=ONE which would keep alpha 0).
                ab.color_write_mask |= VK_COLOR_COMPONENT_A_BIT;
                if (ab.blend_enable) {
                    ab.src_alpha = static_cast<std::uint8_t>(VK_BLEND_FACTOR_ONE);
                    ab.dst_alpha = static_cast<std::uint8_t>(VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA);
                    ab.alpha_op = static_cast<std::uint8_t>(VK_BLEND_OP_ADD);
                }
            }
        }

        if (const auto pit = g_pipe.pipelines.find(key); pit != g_pipe.pipelines.end()) {
            pipe = pit->second;
        } else {
            VkPipelineShaderStageCreateInfo stages_ci[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, key.vs_mod, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, key.ps_mod, "main", nullptr},
            };
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            vi.vertexBindingDescriptionCount = key.num_vbinds;
            vi.pVertexBindingDescriptions = key.vbinds;
            vi.vertexAttributeDescriptionCount = key.num_vattrs;
            vi.pVertexAttributeDescriptions = key.vattrs;

            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
            ia.topology = static_cast<VkPrimitiveTopology>(key.topo);

            VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
            vp.viewportCount = 1;
            vp.scissorCount = 1;

            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.polygonMode = VK_POLYGON_MODE_FILL;
            rs.cullMode = static_cast<VkCullModeFlags>(key.cull_mode);
            rs.frontFace = static_cast<VkFrontFace>(key.front_face);
            rs.depthBiasEnable = key.depth_bias_enable ? VK_TRUE : VK_FALSE;
            rs.lineWidth = 1.0f;

            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
            ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

            VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            ds.depthTestEnable = key.depth_test ? VK_TRUE : VK_FALSE;
            ds.depthWriteEnable = key.depth_write ? VK_TRUE : VK_FALSE;
            ds.depthCompareOp = static_cast<VkCompareOp>(key.depth_compare);
            ds.stencilTestEnable = key.stencil_test ? VK_TRUE : VK_FALSE;
            ds.front.failOp = static_cast<VkStencilOp>(key.front_fail);
            ds.front.depthFailOp = static_cast<VkStencilOp>(key.front_dfail);
            ds.front.passOp = static_cast<VkStencilOp>(key.front_pass);
            ds.front.compareOp = static_cast<VkCompareOp>(key.front_cmp);
            ds.back.failOp = static_cast<VkStencilOp>(key.back_fail);
            ds.back.depthFailOp = static_cast<VkStencilOp>(key.back_dfail);
            ds.back.passOp = static_cast<VkStencilOp>(key.back_pass);
            ds.back.compareOp = static_cast<VkCompareOp>(key.back_cmp);

            VkPipelineColorBlendAttachmentState cba[8]{};
            VkFormat p_color_fmts[8]{};
            for (std::uint32_t i = 0; i < key.color_count; ++i) {
                p_color_fmts[i] = static_cast<VkFormat>(key.color_fmts[i]);
                cba[i].blendEnable = key.att[i].blend_enable ? VK_TRUE : VK_FALSE;
                cba[i].srcColorBlendFactor = static_cast<VkBlendFactor>(key.att[i].src_color);
                cba[i].dstColorBlendFactor = static_cast<VkBlendFactor>(key.att[i].dst_color);
                cba[i].colorBlendOp = static_cast<VkBlendOp>(key.att[i].color_op);
                cba[i].srcAlphaBlendFactor = static_cast<VkBlendFactor>(key.att[i].src_alpha);
                cba[i].dstAlphaBlendFactor = static_cast<VkBlendFactor>(key.att[i].dst_alpha);
                cba[i].alphaBlendOp = static_cast<VkBlendOp>(key.att[i].alpha_op);
                cba[i].colorWriteMask = static_cast<VkColorComponentFlags>(key.att[i].color_write_mask);
            }
            VkPipelineColorBlendStateCreateInfo cb_ci{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
            cb_ci.attachmentCount = key.color_count;
            cb_ci.pAttachments = cba;

            const VkDynamicState dyn_states[7] = {
                VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS, VK_DYNAMIC_STATE_BLEND_CONSTANTS,
                VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK, VK_DYNAMIC_STATE_STENCIL_WRITE_MASK, VK_DYNAMIC_STATE_STENCIL_REFERENCE,
            };
            VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
            dyn.dynamicStateCount = 7;
            dyn.pDynamicStates = dyn_states;

            VkPipelineRenderingCreateInfo rend{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
            rend.colorAttachmentCount = key.color_count;
            rend.pColorAttachmentFormats = p_color_fmts;
            if (depth_fmt != VK_FORMAT_UNDEFINED) {
                rend.depthAttachmentFormat = depth_fmt;
                if (aspect_of(depth_fmt) & VK_IMAGE_ASPECT_STENCIL_BIT) rend.stencilAttachmentFormat = depth_fmt;
            }

            VkGraphicsPipelineCreateInfo gp{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            gp.pNext = &rend;
            gp.stageCount = 2;
            gp.pStages = stages_ci;
            gp.pVertexInputState = &vi;
            gp.pInputAssemblyState = &ia;
            gp.pViewportState = &vp;
            gp.pRasterizationState = &rs;
            gp.pMultisampleState = &ms;
            gp.pDepthStencilState = &ds;
            gp.pColorBlendState = &cb_ci;
            gp.pDynamicState = &dyn;
            gp.layout = g_pipe.layout;
            if (vkCreateGraphicsPipelines(context().device, context().pipeline_cache, 1, &gp, nullptr, &pipe) != VK_SUCCESS)
                fail(c, "vkCreateGraphicsPipelines failed");
            g_pipe.pipelines.emplace(key, pipe);
            ++g_pipe.pipelines_created;
            g_pipe.last_pipeline_create_tp = std::chrono::steady_clock::now();
        }
        num_vbinds = key.num_vbinds;
        g_exec.cached_pipe = pipe;
        g_exec.cached_vs = vs;
        g_exec.cached_ps = ps;
        g_exec.cached_topo = topo;
        g_exec.cached_num_vbinds = num_vbinds;
        g_exec.cached_dummy_vbo_slot = dummy_vbo_slot;
        g_exec.cached_frag_coord_scale_q = cur_fc_scale_q;
        g_exec.cached_vr_hud_alpha = is_vr_hud_draw;
        g_exec.pipeline_dirty = false;
    }

    const std::uint64_t ubo_align = std::max<std::uint64_t>(256, context().props.limits.minUniformBufferOffsetAlignment);
    auto alloc_ring = [&](std::uint64_t bytes, void*& out_ptr) -> std::uint64_t {
        return alloc_ubo_ring(bytes, ubo_align, out_ptr);
    };

    const std::uint8_t aniso_override = host_anisotropy_max();
    const bool can_reuse_ds =
        !g_exec.cb_ds_dirty && g_exec.cb_bound_ds != VK_NULL_HANDLE &&
        g_exec.cb_ds_prog == prog && g_exec.cb_ds_prog_gen == prog_gen &&
        g_exec.cb_ds_aniso == aniso_override;

    VkDescriptorSet ds = g_exec.cb_bound_ds;
    std::uint32_t nw = 0;

    if (!can_reuse_ds) {
        const std::uint32_t ubo_mask_v = vs->io.ubo_mask & ((1u << shader::kNumBanks) - 1u);
        const std::uint32_t ubo_mask_p = ps->io.ubo_mask & ((1u << shader::kNumBanks) - 1u);
        const bool need_ds = (ubo_mask_v | ubo_mask_p | vs->io.tex_slots | ps->io.tex_slots) != 0u;
        if (need_ds) {
            auto& fs = g_pipe.frames[g_pipe.active_slot];
            if (fs.ds_batch_pos >= fs.ds_batch_cnt) {
                fs.ds_batch_pos = 0;
                fs.ds_batch_cnt = 0;
                VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
                dsai.descriptorPool = fs.desc_pool;
                dsai.descriptorSetCount = PipeInfra::FrameSlot::kDsBatchSize;
                dsai.pSetLayouts = g_pipe.dsl_batch;
                if (vkAllocateDescriptorSets(context().device, &dsai, fs.ds_batch) == VK_SUCCESS) {
                    fs.ds_batch_cnt = PipeInfra::FrameSlot::kDsBatchSize;
                } else {
                    dsai.descriptorSetCount = 1;
                    dsai.pSetLayouts = &g_pipe.dsl;
                    if (vkAllocateDescriptorSets(context().device, &dsai, &fs.ds_batch[0]) != VK_SUCCESS) return;
                    fs.ds_batch_cnt = 1;
                }
            }
            ds = fs.ds_batch[fs.ds_batch_pos++];

            VkDescriptorBufferInfo buf_infos[36]{};
            VkDescriptorImageInfo img_infos[2][shader::kMaxTexSlots]{};
            VkWriteDescriptorSet writes[36 + 2 * shader::kMaxTexSlots]{};

            const bool snap_imported_ubo = g_vr_stereo_ubo_snapshot.load(std::memory_order_relaxed) ||
                                           g_vr_hud_capture_enabled.load(std::memory_order_relaxed);
            auto bind_ubo_va = [&](std::uint64_t va, std::uint64_t want_sz, VkDescriptorBufferInfo& out) {
                std::uint64_t off = 0;
                if (!va || !want_sz) return false;
                Pool* pool = pool_at(va, off);
                if (!pool || off >= pool->size) return false;
                const std::uint64_t max_ubo = std::min<std::uint64_t>(0x10000, context().props.limits.maxUniformBufferRange);
                const std::uint64_t sz = std::min({want_sz, pool->size - off, max_ubo});
                const std::uint64_t range = std::max<std::uint64_t>(16, sz);
                const std::uint64_t phys_va = pool->gpu_va + off;
                if (pool->imported) {
                    // In FirstPerson6Dof stereo mode, Eye 1 immediately mutates shared Guest RAM camera/scene UBOs
                    // while Eye 0's VkCommandBuffer is still executing asynchronously on the GPU. Snapshot CPU-written
                    // host-imported UBOs into the active submit's ubo_ring slice (deduplicated O(1) per submit) so
                    // Eye 0 and Eye 1 stay 100% isolated with zero wait_gpu_idle(). Ranges updated on GPU via
                    // vkCmdUpdateBuffer / CopyTextureToBuffer stay on pool->buffer and serialize via queue barriers.
                    if (snap_imported_ubo && sz <= 0x10000 && pool->storage && m.contains(pool->storage + off, sz) &&
                        !g_exec.is_phys_va_gpu_updated(phys_va, sz)) {
                        const std::uint32_t cur_gen = g_exec.ubo_snap_gen;
                        const std::size_t mask = ExecState::kUboSnapSlots - 1u;
                        const std::size_t h0 = static_cast<std::size_t>((phys_va >> 4) ^ (phys_va >> 17) ^
                                                                        (range * 0x9e3779b97f4a7c15ull)) &
                                               mask;
                        std::size_t empty_slot = ExecState::kUboSnapSlots;
                        for (std::size_t p_i = 0; p_i < 16u; ++p_i) {
                            const std::size_t idx = (h0 + p_i) & mask;
                            const auto& ent = g_exec.ubo_snap_table[idx];
                            if (ent.gen == cur_gen) {
                                if (ent.phys_va == phys_va && ent.range == range) {
                                    out = {g_pipe.ubo_ring.buffer, ent.roff, range};
                                    return true;
                                }
                            } else if (empty_slot == ExecState::kUboSnapSlots) {
                                empty_slot = idx;
                                break;
                            }
                        }
                        void* dst_p = nullptr;
                        const std::uint64_t roff = alloc_ring(range, dst_p);
                        if (roff != UINT64_MAX) {
                            std::memcpy(dst_p, m.host(pool->storage + off), sz);
                            if (range > sz) std::memset(static_cast<std::uint8_t*>(dst_p) + sz, 0, range - sz);
                            const std::size_t store_idx = (empty_slot < ExecState::kUboSnapSlots) ? empty_slot : h0;
                            g_exec.ubo_snap_table[store_idx] = {phys_va, range, roff, cur_gen};
                            out = {g_pipe.ubo_ring.buffer, roff, range};
                            return true;
                        }
                    }
                    if (off % ubo_align == 0 && off + range <= pool->size) {
                        out = {pool->buffer, off, range};
                        return true;
                    }
                }
                if (!g_exec.updated_pool_vas.empty() && g_exec.updated_pool_vas.count(pool->gpu_va) && off + range <= pool->size) {
                    void* p = nullptr;
                    const std::uint64_t roff = alloc_ring(range, p);
                    if (roff != UINT64_MAX) {
                        end_rendering_if_active(cb);
                        if (range > sz) std::memset(static_cast<std::uint8_t*>(p) + sz, 0, range - sz);
                        const VkBufferCopy cr{off, roff, sz};
                        vkCmdCopyBuffer(cb, pool->buffer, g_pipe.ubo_ring.buffer, 1, &cr);
                        VkMemoryBarrier bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                        bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        bar.dstAccessMask = VK_ACCESS_UNIFORM_READ_BIT;
                        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &bar, 0,
                                             nullptr, 0, nullptr);
                        out = {g_pipe.ubo_ring.buffer, roff, range};
                        return true;
                    }
                }
                if (const auto ga = nvn::gpu_to_guest(va); ga && sz <= 0x10000 && m.contains(*ga, sz)) {
                    void* p = nullptr;
                    const std::uint64_t roff = alloc_ring(range, p);
                    if (roff != UINT64_MAX) {
                        std::memcpy(p, m.host(*ga), sz);
                        if (range > sz) std::memset(static_cast<std::uint8_t*>(p) + sz, 0, range - sz);
                        out = {g_pipe.ubo_ring.buffer, roff, range};
                        return true;
                    }
                }
                return false;
            };

            const std::uint32_t ubo_masks[2] = {ubo_mask_v, ubo_mask_p};
            for (std::uint32_t st = 0; st < 2; ++st) {
                for (std::uint32_t m_bits = ubo_masks[st]; m_bits; m_bits &= m_bits - 1) {
                    const std::uint32_t bank = static_cast<std::uint32_t>(std::countr_zero(m_bits));
                    VkDescriptorBufferInfo& bi = buf_infos[nw];
                    if (bank == 0) {
                        if (g_exec.ssbo_dirty[st]) {
                            bool any_ssbo = false;
                            for (std::uint32_t i = 0; i < 16; ++i) {
                                if (g_exec.ssbos[st][i].va && g_exec.ssbos[st][i].size) {
                                    any_ssbo = true;
                                    break;
                                }
                            }
                            if (!any_ssbo) {
                                g_exec.cached_bank0_bi[st] = {g_pipe.dummy_buf.buffer, 0, 512};
                            } else {
                                g_exec.cached_bank0_bi[st] = {g_pipe.dummy_buf.buffer, 0, 0x1000};
                                void* p = nullptr;
                                const std::uint64_t roff = alloc_ring(512, p);
                                if (roff != UINT64_MAX) {
                                    std::memset(p, 0, 512);
                                    for (std::uint32_t i = 0; i < 16; ++i) {
                                        const auto& sb = g_exec.ssbos[st][i];
                                        if (!sb.va || !sb.size) continue;
                                        std::uint64_t off = 0;
                                        if (Pool* pool = pool_at(sb.va, off)) {
                                            const std::uint64_t bda = pool->vk_bda + off;
                                            const std::uint32_t sz = static_cast<std::uint32_t>(sb.size);
                                            std::memcpy(static_cast<std::uint8_t*>(p) + 0x110 + i * 16, &bda, 8);
                                            std::memcpy(static_cast<std::uint8_t*>(p) + 0x110 + i * 16 + 8, &sz, 4);
                                        }
                                    }
                                    g_exec.cached_bank0_bi[st] = {g_pipe.ubo_ring.buffer, roff, 512};
                                }
                            }
                            g_exec.ssbo_dirty[st] = false;
                        }
                        bi = g_exec.cached_bank0_bi[st];
                    } else {
                        if (bank == 1 && (prog->c1_va[st] != g_exec.cached_c1_va[st] ||
                                          prog->c1_size[st] != g_exec.cached_c1_size[st])) {
                            g_exec.cached_c1_va[st] = prog->c1_va[st];
                            g_exec.cached_c1_size[st] = prog->c1_size[st];
                            g_exec.ubo_dirty_mask[st] |= (1u << 1);
                        }
                        if ((g_exec.ubo_dirty_mask[st] >> bank) & 1u) {
                            VkDescriptorBufferInfo resolved = {g_pipe.dummy_buf.buffer, 0, 0x1000};
                            bool bound = false;
                            if (bank == 1 && prog->c1_size[st] > 0)
                                bound = bind_ubo_va(prog->c1_va[st], prog->c1_size[st], resolved);
                            if (!bound) bind_ubo_va(g_exec.ubos[st][bank].va, g_exec.ubos[st][bank].size, resolved);
                            g_exec.cached_ubo_bi[st][bank] = resolved;
                            g_exec.ubo_dirty_mask[st] &= ~(1u << bank);
                        }
                        bi = g_exec.cached_ubo_bi[st][bank];
                    }
                    writes[nw] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, shader::kUboBindingBase[st] + bank, 0, 1,
                                  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bi, nullptr};
                    ++nw;
                }
            }

            if (!g_exec.cached_tex_pool_valid) {
                const auto tpit = g_tex_slots.find(g_exec.texture_pool);
                g_exec.cached_tex_pool_tbl = (tpit != g_tex_slots.end()) ? &tpit->second : nullptr;
                g_exec.cached_tex_pool_valid = true;
            }
            if (!g_exec.cached_samp_pool_valid) {
                const auto spit = g_registered_samplers.find(g_exec.sampler_pool);
                g_exec.cached_samp_pool_tbl = (spit != g_registered_samplers.end()) ? &spit->second : nullptr;
                g_exec.cached_samp_pool_valid = true;
            }
            TexPoolTable* tex_pool_tbl = g_exec.cached_tex_pool_tbl;
            SamplerPoolTable* samp_pool_tbl = g_exec.cached_samp_pool_tbl;

            std::uint32_t num_sampled = 0;
            for (std::uint32_t st = 0; st < 2; ++st) {
                const shader::ShaderIO& sio = (st == 0 ? vs->io : ps->io);
                for (std::uint32_t m_bits = sio.tex_slots; m_bits; m_bits &= m_bits - 1) {
                    const std::uint32_t slot = static_cast<std::uint32_t>(std::countr_zero(m_bits));
                    const shader::TexDim dim = sio.tex_dim[slot] != shader::TexDim::None ? sio.tex_dim[slot] : shader::TexDim::Tex2D;
                    VkDescriptorImageInfo& ii = img_infos[st][slot];
                    ii = {g_pipe.default_sampler, dummy_view_for(dim), VK_IMAGE_LAYOUT_GENERAL};
                    if (g_exec.tex_bound_mask[st] >> slot & 1u) {
                        const std::uint64_t handle = g_exec.textures[st][slot];
                        const std::uint32_t tid = static_cast<std::uint32_t>(handle & 0xFFFFF);
                        const std::uint32_t sid = static_cast<std::uint32_t>((handle >> 20) & 0xFFF);
                        if (tex_pool_tbl) {
                            if (TexSlot* ts = tex_pool_tbl->find(tid)) {
                                if (Texture* t = ts->tex_ptr ? ts->tex_ptr.get() : texture_ptr(ts->texture)) {
                                    g_exec.cb_ds_sampled_texs[num_sampled++] = t;
                                    if (!t->contents) upload_contents(c, m, *t);
                                    const std::size_t d_idx = static_cast<std::size_t>(dim);
                                    if (d_idx < 8 && t == ts->tex_ptr.get()) {
                                        if (ts->cached_views[d_idx] == VK_NULL_HANDLE)
                                            ts->cached_views[d_idx] =
                                                ensure_sampled_view(c, *t, dim, ts->view.valid() ? &ts->view : nullptr);
                                        ii.imageView = ts->cached_views[d_idx];
                                    } else {
                                        ii.imageView = ensure_sampled_view(c, *t, dim, ts->view.valid() ? &ts->view : nullptr);
                                    }
                                }
                            }
                        }
                        if (samp_pool_tbl) {
                            if (SamplerSlot* ss = samp_pool_tbl->find(sid)) {
                                if (ss->vk == VK_NULL_HANDLE || ss->vk_aniso_override != aniso_override) {
                                    ss->vk = get_vk_sampler(ss->state, aniso_override);
                                    ss->vk_aniso_override = aniso_override;
                                }
                                ii.sampler = ss->vk;
                            }
                        }
                    }
                    writes[nw] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, shader::kTexBindingBase[st] + slot, 0, 1,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii, nullptr, nullptr};
                    ++nw;
                }
            }
            g_exec.cb_ds_num_sampled = num_sampled;
            if (nw) vkUpdateDescriptorSets(context().device, nw, writes, 0, nullptr);
        }
    }

    // Begin dynamic rendering only when switching render targets or breaking a self-feedback hazard.
    if (g_exec.in_rendering) {
        bool self_hazard = false;
        const std::uint32_t ns = (can_reuse_ds || nw) ? g_exec.cb_ds_num_sampled : 0u;
        for (std::uint32_t si = 0; si < ns && !self_hazard; ++si) {
            Texture* st = g_exec.cb_ds_sampled_texs[si];
            if (st == g_exec.active_depth_tex) self_hazard = true;
            for (std::uint32_t ci = 0; ci < g_exec.active_color_count && !self_hazard; ++ci)
                if (st == g_exec.active_color_tex[ci]) self_hazard = true;
        }
        if (self_hazard) end_rendering_if_active(cb);
    }

    for (std::uint32_t i = 0; i < g_exec.color_count; ++i)
        if (rts[i]) rts[i]->contents = true;
    if (depth_t) depth_t->contents = true;

    bool same_rt = g_exec.in_rendering && g_exec.active_rt_w == rt_w && g_exec.active_rt_h == rt_h &&
                   g_exec.active_color_count == g_exec.color_count && g_exec.active_depth_tex == depth_t &&
                   g_exec.active_depth_view == depth_view_vk;
    for (std::uint32_t i = 0; same_rt && i < g_exec.color_count; ++i)
        if (g_exec.active_color_tex[i] != rts[i] || g_exec.active_color_views[i] != rt_views_vk[i]) same_rt = false;

    if (!same_rt) {
        end_rendering_if_active(cb);
        VkRenderingAttachmentInfo color_att[8]{};
        for (std::uint32_t i = 0; i < g_exec.color_count; ++i) {
            color_att[i] = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            color_att[i].imageView = rt_views_vk[i];
            color_att[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            color_att[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            color_att[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        }
        VkRenderingAttachmentInfo depth_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        if (depth_t) {
            depth_att.imageView = depth_view_vk;
            depth_att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            depth_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        }
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {rt_w, rt_h}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = g_exec.color_count;
        ri.pColorAttachments = color_att;
        if (depth_t) {
            if (aspect_of(depth_fmt) & VK_IMAGE_ASPECT_DEPTH_BIT) ri.pDepthAttachment = &depth_att;
            if (aspect_of(depth_fmt) & VK_IMAGE_ASPECT_STENCIL_BIT) ri.pStencilAttachment = &depth_att;
        }
        vkCmdBeginRendering(cb, &ri);
        g_exec.in_rendering = true;
        g_exec.active_rt_w = rt_w;
        g_exec.active_rt_h = rt_h;
        g_exec.active_color_count = g_exec.color_count;
        for (std::uint32_t i = 0; i < g_exec.color_count; ++i) {
            g_exec.active_color_tex[i] = rts[i];
            g_exec.active_color_views[i] = rt_views_vk[i];
        }
        for (std::uint32_t i = g_exec.color_count; i < 8; ++i) {
            g_exec.active_color_tex[i] = nullptr;
            g_exec.active_color_views[i] = VK_NULL_HANDLE;
        }
        g_exec.active_depth_tex = depth_t;
        g_exec.active_depth_view = depth_view_vk;
    }

    if (pipe != g_exec.cb_bound_pipe) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        g_exec.cb_bound_pipe = pipe;
    }
    if (!can_reuse_ds && nw) {
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_pipe.layout, 0, 1, &ds, 0, nullptr);
        g_exec.cb_bound_ds = ds;
        g_exec.cb_ds_prog = prog;
        g_exec.cb_ds_prog_gen = prog_gen;
        g_exec.cb_ds_aniso = aniso_override;
        g_exec.cb_ds_dirty = false;
    }

    const bool has_vp = g_exec.has_viewport && g_exec.viewport[2] > 0.f && g_exec.viewport[3] != 0.f;
    const float vpx = has_vp ? (g_exec.viewport[0] * scale_x) : 0.f;
    const float vpy = has_vp ? (g_exec.viewport[1] * scale_y) : 0.f;
    const float vpw = has_vp ? (g_exec.viewport[2] * scale_x) : static_cast<float>(rt_w);
    const float vph = has_vp ? (g_exec.viewport[3] * scale_y) : static_cast<float>(rt_h);
    const float base_y_vk = (g_window_origin_mode == 0) ? (static_cast<float>(rt_h) - (vpy + vph)) : vpy;
    const VkViewport vport{vpx, base_y_vk + vph, vpw, -vph, 0.f, 1.f};
    if ((g_exec.cb_dyn_dirty & 0x1u) || !g_exec.cb_has_last_vp ||
        std::memcmp(&vport, &g_exec.cb_last_vp, sizeof vport) != 0) {
        vkCmdSetViewport(cb, 0, 1, &vport);
        g_exec.cb_last_vp = vport;
        g_exec.cb_has_last_vp = true;
        g_exec.cb_dyn_dirty &= ~0x1u;
    }

    const VkRect2D sc = compute_scissor_rect(logical_w, logical_h, rt_w, rt_h);
    if ((g_exec.cb_dyn_dirty & 0x2u) || !g_exec.cb_has_last_sc ||
        std::memcmp(&sc, &g_exec.cb_last_sc, sizeof sc) != 0) {
        vkCmdSetScissor(cb, 0, 1, &sc);
        g_exec.cb_last_sc = sc;
        g_exec.cb_has_last_sc = true;
        g_exec.cb_dyn_dirty &= ~0x2u;
    }
    if (g_exec.cb_dyn_dirty & 0x4u) {
        vkCmdSetBlendConstants(cb, g_exec.blend_color);
        g_exec.cb_dyn_dirty &= ~0x4u;
    }
    if (g_exec.cb_dyn_dirty & 0x8u) {
        vkCmdSetStencilCompareMask(cb, VK_STENCIL_FACE_FRONT_BIT, g_exec.stencil_val_mask[0]);
        vkCmdSetStencilCompareMask(cb, VK_STENCIL_FACE_BACK_BIT, g_exec.stencil_val_mask[1]);
        g_exec.cb_dyn_dirty &= ~0x8u;
    }
    if (g_exec.cb_dyn_dirty & 0x10u) {
        vkCmdSetStencilWriteMask(cb, VK_STENCIL_FACE_FRONT_BIT, g_exec.stencil_wmask[0]);
        vkCmdSetStencilWriteMask(cb, VK_STENCIL_FACE_BACK_BIT, g_exec.stencil_wmask[1]);
        g_exec.cb_dyn_dirty &= ~0x10u;
    }
    if (g_exec.cb_dyn_dirty & 0x20u) {
        vkCmdSetStencilReference(cb, VK_STENCIL_FACE_FRONT_BIT, g_exec.stencil_ref[0]);
        vkCmdSetStencilReference(cb, VK_STENCIL_FACE_BACK_BIT, g_exec.stencil_ref[1]);
        g_exec.cb_dyn_dirty &= ~0x20u;
    }
    if (g_exec.cb_dyn_dirty & 0x40u) {
        vkCmdSetDepthBias(cb, g_exec.depth_bias_units, context().depth_bias_clamp ? g_exec.depth_bias_clamp : 0.f,
                          g_exec.depth_bias_factor);
        g_exec.cb_dyn_dirty &= ~0x40u;
    }

    if (num_vbinds > 0) {
        const std::uint32_t nb = std::min<std::uint32_t>(num_vbinds, 32u);
        const std::uint32_t relevant_mask = (nb >= 16u) ? 0xFFFFu : ((1u << nb) - 1u);
        if ((g_exec.vbo_dirty_mask & relevant_mask) != 0u || nb != g_exec.cb_last_num_vbinds ||
            dummy_vbo_slot != g_exec.cb_last_dummy_vbo_slot) {
            VkBuffer vbufs[32]{};
            VkDeviceSize voffs[32]{};
            for (std::uint32_t s = 0; s < nb; ++s) {
                if (static_cast<std::int32_t>(s) == dummy_vbo_slot) {
                    vbufs[s] = g_pipe.dummy_buf.buffer;
                    voffs[s] = 0xFF00;
                    continue;
                }
                std::uint64_t off = 0;
                Pool* p = (s < 16 && g_exec.vbos[s].va) ? pool_at(g_exec.vbos[s].va, off) : nullptr;
                vbufs[s] = p ? p->buffer : g_pipe.dummy_buf.buffer;
                voffs[s] = p ? off : 0;
            }
            if (nb != g_exec.cb_last_num_vbinds ||
                std::memcmp(vbufs, g_exec.cb_last_vbufs, nb * sizeof(VkBuffer)) != 0 ||
                std::memcmp(voffs, g_exec.cb_last_voffs, nb * sizeof(VkDeviceSize)) != 0) {
                vkCmdBindVertexBuffers(cb, 0, nb, vbufs, voffs);
                std::memcpy(g_exec.cb_last_vbufs, vbufs, nb * sizeof(VkBuffer));
                std::memcpy(g_exec.cb_last_voffs, voffs, nb * sizeof(VkDeviceSize));
                g_exec.cb_last_num_vbinds = nb;
            }
            g_exec.cb_last_dummy_vbo_slot = dummy_vbo_slot;
            g_exec.vbo_dirty_mask &= ~relevant_mask;
        }
    }

    switch (cmd.draw_kind) {
    case DrawKind::Arrays:
        vkCmdDraw(cb, static_cast<std::uint32_t>(cmd.x[2]), 1, static_cast<std::uint32_t>(cmd.x[1]), 0);
        break;
    case DrawKind::ArraysInstanced:
        vkCmdDraw(cb, static_cast<std::uint32_t>(cmd.x[2]), static_cast<std::uint32_t>(cmd.x[4]),
                  static_cast<std::uint32_t>(cmd.x[1]), static_cast<std::uint32_t>(cmd.x[3]));
        break;
    case DrawKind::Elements:
    case DrawKind::ElementsBaseVertex:
    case DrawKind::ElementsInstanced: {
        const std::uint32_t count = static_cast<std::uint32_t>(cmd.x[2]);
        std::uint64_t off = 0;
        Pool* ip = pool_at(cmd.x[3], off);
        if (ip && count > 0 && off < ip->size) {
            const std::uint32_t it = static_cast<std::uint32_t>(cmd.x[1]);
            const std::uint32_t elem = (it == 0) ? 1u : (it == 2) ? 4u : 2u;
            const std::uint32_t safe_count = static_cast<std::uint32_t>(std::min<std::uint64_t>(count, (ip->size - off) / elem));
            VkBuffer ibuf = ip->buffer;
            VkDeviceSize ioff = off;
            const VkIndexType itype = (it == 2) ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16;
            bool ready = false;
            if (safe_count > 0) {
                if (it == 0) {
                    const auto ga = nvn::gpu_to_guest(cmd.x[3]);
                    void* dst = nullptr;
                    const std::uint64_t roff = (ga && m.contains(*ga, safe_count)) ? alloc_ring(std::uint64_t(safe_count) * 2, dst) : UINT64_MAX;
                    if (roff != UINT64_MAX) {
                        const auto* src = m.host(*ga);
                        auto* u16 = static_cast<std::uint16_t*>(dst);
                        for (std::uint32_t i = 0; i < safe_count; ++i) u16[i] = src[i];
                        ibuf = g_pipe.ubo_ring.buffer;
                        ioff = roff;
                        ready = true;
                    }
                } else if ((off & (elem - 1)) != 0) {
                    const auto ga = nvn::gpu_to_guest(cmd.x[3]);
                    const std::uint64_t bytes = std::uint64_t(safe_count) * elem;
                    void* dst = nullptr;
                    const std::uint64_t roff = (ga && m.contains(*ga, bytes)) ? alloc_ring(bytes, dst) : UINT64_MAX;
                    if (roff != UINT64_MAX) {
                        std::memcpy(dst, m.host(*ga), bytes);
                        ibuf = g_pipe.ubo_ring.buffer;
                        ioff = roff;
                        ready = true;
                    }
                } else {
                    ready = true;
                }
            }
            if (ready) {
                if (ibuf != g_exec.cb_last_ibuf || ioff != g_exec.cb_last_ioff || itype != g_exec.cb_last_itype) {
                    vkCmdBindIndexBuffer(cb, ibuf, ioff, itype);
                    g_exec.cb_last_ibuf = ibuf;
                    g_exec.cb_last_ioff = ioff;
                    g_exec.cb_last_itype = itype;
                }
                const std::int32_t base_v =
                    (cmd.draw_kind == DrawKind::ElementsBaseVertex || cmd.draw_kind == DrawKind::ElementsInstanced)
                        ? static_cast<std::int32_t>(cmd.x[4])
                        : 0;
                const std::uint32_t base_i =
                    (cmd.draw_kind == DrawKind::ElementsInstanced) ? static_cast<std::uint32_t>(cmd.x[5]) : 0;
                const std::uint32_t inst_c =
                    (cmd.draw_kind == DrawKind::ElementsInstanced) ? static_cast<std::uint32_t>(cmd.x[6]) : 1;
                if (inst_c > 0) vkCmdDrawIndexed(cb, safe_count, inst_c, 0, base_v, base_i);
            }
        }
        break;
    }
    case DrawKind::Other: break;
    }
}

void execute_list(GuestContext& c, GuestMemory& m, VkCommandBuffer cb, const CmdList& list, int depth);
void execute(GuestContext& c, GuestMemory& m, VkCommandBuffer cb, const Command& cmd, int depth) {
    const std::uint64_t* x = cmd.x;
    switch (cmd.op) {
    case Op::SetRenderTargets:
        g_exec.color_count = static_cast<std::uint32_t>(std::min<std::uint64_t>(x[0], 8));
        for (std::uint32_t i = 0; i < 8; ++i) {
            g_exec.colors[i] = i < cmd.extra.size() ? cmd.extra[i] : 0;
            g_exec.color_tex[i] = i < cmd.extra.size() && i < cmd.rts.size() ? cmd.rts[i] : nullptr;
            g_exec.color_views[i] = i < cmd.rt_views.size() ? cmd.rt_views[i] : nvn::TextureViewData{};
        }
        g_exec.depth = x[3];
        g_exec.depth_tex = (!cmd.rts.empty()) ? cmd.rts.back() : nullptr;
        g_exec.depth_view = cmd.depth_view;
        for (std::uint32_t i = 0; i < g_exec.color_count; ++i)
            if (Texture* t = g_exec.color_tex[i] ? g_exec.color_tex[i].get() : texture_ptr(g_exec.colors[i]))
                ensure_image(c, *t), t->contents = true;
        if (Texture* t = g_exec.depth_tex ? g_exec.depth_tex.get() : texture_ptr(g_exec.depth))
            ensure_image(c, *t), t->contents = true;
        g_exec.rt_dirty = true;
        g_exec.cb_dyn_dirty |= 0x3u;
        break;
    case Op::SetViewport:
        for (int i = 0; i < 4; ++i) g_exec.viewport[i] = static_cast<float>(static_cast<std::int32_t>(x[i]));
        g_exec.has_viewport = true;
        g_exec.cb_dyn_dirty |= 0x1u;
        break;
    case Op::SetScissor:
        for (int i = 0; i < 4; ++i) g_exec.scissor[i] = static_cast<std::int32_t>(x[i]);
        g_exec.has_scissor = true;
        g_exec.cb_dyn_dirty |= 0x2u;
        break;
    case Op::SetViewports:  // first rectangle, as floats
        if (x[0] == 0 && cmd.extra.size() == 2) {
            std::memcpy(g_exec.viewport, cmd.extra.data(), sizeof g_exec.viewport);
            g_exec.has_viewport = true;
            g_exec.cb_dyn_dirty |= 0x1u;
        }
        break;
    case Op::SetScissors:
        if (x[0] == 0 && cmd.extra.size() == 2) {
            std::memcpy(g_exec.scissor, cmd.extra.data(), sizeof g_exec.scissor);
            g_exec.has_scissor = true;
            g_exec.cb_dyn_dirty |= 0x2u;
        }
        break;
    case Op::ClearColor: {  // (index, const T color[4], mask); shortcut: the channel mask is not applied
        const std::uint32_t index = static_cast<std::uint32_t>(x[0]);
        Texture* t = index < g_exec.color_count ? (g_exec.color_tex[index] ? g_exec.color_tex[index].get() : texture_ptr(g_exec.colors[index])) : nullptr;
        if (!t || (x[2] & 0xF) == 0 || cmd.extra.size() != 2) break;
        ensure_image(c, *t);
        const VkFormat f = vk_format(t->desc.format);
        if (is_depth_stencil(f) || is_compressed(f)) break;
        const nvn::TextureViewData* cv = (index < 8 && g_exec.color_views[index].valid()) ? &g_exec.color_views[index] : nullptr;
        std::uint32_t mw = t->vk_width, mh = t->vk_height, lmw = t->desc.width, lmh = t->desc.height;
        const VkImageView rtv = ensure_rt_view(c, *t, cv, &mw, &mh, nullptr, &lmw, &lmh);
        if (!rtv) break;
        const VkRect2D sc = compute_scissor_rect(lmw, lmh, mw, mh);
        if (sc.extent.width == 0 || sc.extent.height == 0) break;
        end_rendering_if_active(cb);
        VkClearColorValue v;
        std::memcpy(&v, cmd.extra.data(), sizeof v);  // float, int and uint clears share the bit pattern
        const bool single_sub = (t->desc.target != kTarget3D && t->vk_layers == 1 && t->vk_levels == 1);
        if (!cv && single_sub && sc.offset.x == 0 && sc.offset.y == 0 && sc.extent.width == mw && sc.extent.height == mh) {
            const VkImageSubresourceRange r = whole(VK_IMAGE_ASPECT_COLOR_BIT);
            emit_pre_transfer_barrier(cb, VK_ACCESS_TRANSFER_WRITE_BIT);
            vkCmdClearColorImage(cb, t->image, VK_IMAGE_LAYOUT_GENERAL, &v, 1, &r);
            emit_post_transfer_barrier(cb);
        } else {
            VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            ca.imageView = rtv;
            ca.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, {mw, mh}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &ca;
            vkCmdBeginRendering(cb, &ri);
            VkClearAttachment batt{};
            batt.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            batt.colorAttachment = 0;
            batt.clearValue.color = v;
            const VkClearRect brect{sc, 0, 1};
            vkCmdClearAttachments(cb, 1, &batt, 1, &brect);
            vkCmdEndRendering(cb);
            emit_render_barrier(cb);
        }
        t->contents = true;
        break;
    }
    case Op::ClearDepthStencil: {  // (float depth in V0, NVNboolean depth mask, int stencil, int stencil mask)
        Texture* t = g_exec.depth_tex ? g_exec.depth_tex.get() : texture_ptr(g_exec.depth);
        if (!t) break;
        ensure_image(c, *t);
        const VkImageAspectFlags have = aspect_of(vk_format(t->desc.format));
        VkImageAspectFlags aspect = 0;
        if (x[0] & 1) aspect |= have & VK_IMAGE_ASPECT_DEPTH_BIT;
        if (x[2] & 0xFF) aspect |= have & VK_IMAGE_ASPECT_STENCIL_BIT;
        if (!aspect) break;
        VkClearDepthStencilValue v;
        std::memcpy(&v.depth, &cmd.v[0], sizeof v.depth);
        v.stencil = static_cast<std::uint32_t>(x[1]);
        const nvn::TextureViewData* dv = g_exec.depth_view.valid() ? &g_exec.depth_view : nullptr;
        std::uint32_t mw = t->vk_width, mh = t->vk_height, lmw = t->desc.width, lmh = t->desc.height;
        const VkImageView rtv = ensure_rt_view(c, *t, dv, &mw, &mh, nullptr, &lmw, &lmh);
        if (!rtv) break;
        const VkRect2D sc = compute_scissor_rect(lmw, lmh, mw, mh);
        if (sc.extent.width == 0 || sc.extent.height == 0) break;
        end_rendering_if_active(cb);
        const bool single_sub = (t->desc.target != kTarget3D && t->vk_layers == 1 && t->vk_levels == 1);
        if (!dv && single_sub && sc.offset.x == 0 && sc.offset.y == 0 && sc.extent.width == mw && sc.extent.height == mh) {
            const VkImageSubresourceRange r = whole(aspect);
            emit_pre_transfer_barrier(cb, VK_ACCESS_TRANSFER_WRITE_BIT);
            vkCmdClearDepthStencilImage(cb, t->image, VK_IMAGE_LAYOUT_GENERAL, &v, 1, &r);
            emit_post_transfer_barrier(cb);
        } else {
            VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            da.imageView = rtv;
            da.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            da.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, {mw, mh}};
            ri.layerCount = 1;
            if (aspect & VK_IMAGE_ASPECT_DEPTH_BIT) ri.pDepthAttachment = &da;
            if (aspect & VK_IMAGE_ASPECT_STENCIL_BIT) ri.pStencilAttachment = &da;
            vkCmdBeginRendering(cb, &ri);
            VkClearAttachment batt{};
            batt.aspectMask = aspect;
            batt.clearValue.depthStencil = v;
            const VkClearRect brect{sc, 0, 1};
            vkCmdClearAttachments(cb, 1, &batt, 1, &brect);
            vkCmdEndRendering(cb);
            emit_render_barrier(cb);
        }
        t->contents = true;
        break;
    }
    case Op::CopyBufferToTexture: {  // (NVNbufferAddress src, NVNtexture* dst, view, region, flags)
        const std::shared_ptr<Texture> th = (!cmd.rts.empty() && cmd.rts[0]) ? cmd.rts[0] : find_texture(m, x[1]);
        Texture* t = th.get();
        std::uint64_t off = 0;
        Pool* p = pool_at(x[0], off);
        if (!t || !p || cmd.extra.size() != 3) break;
        const Region rg = region_of(cmd.extra.data());
        t->cpu_uploaded = true;
        if (t->image && t->res_scale_q > 4u && !t->is_window_tex && rg.x == 0 && rg.y == 0 &&
            rg.w == static_cast<std::int32_t>(t->desc.width) && rg.h == static_cast<std::int32_t>(t->desc.height)) {
            reset_texture_to_unscaled(*t);
        }
        ensure_image(c, *t);
        const VkFormat fmt = vk_format(t->desc.format);
        const std::uint32_t block = is_compressed(fmt) ? 4 : 1, bpb = format_bytes(t->desc.format);
        if (off + 1 > p->size) break;
        const VkImageSubresourceLayers sub = layers_of(*t, rg.z, rg.d);
        const std::uint32_t cw = static_cast<std::uint32_t>(std::max(1, rg.w));
        const std::uint32_t ch = static_cast<std::uint32_t>(std::max(1, rg.h));
        if (t->res_scale_q > 4u && t->desc.target == kTarget2D && !is_compressed(fmt) && !is_depth_stencil(fmt) &&
            blit_supported(fmt, VK_FORMAT_FEATURE_BLIT_SRC_BIT) && blit_supported(fmt, VK_FORMAT_FEATURE_BLIT_DST_BIT)) {
            const VkImage tmp = create_temp_image_2d(
                fmt, cw, ch, sub.layerCount, VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                g_exec.temp_images);
            if (tmp) {
                end_rendering_if_active(cb);
                emit_pre_transfer_barrier(cb, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
                VkImageMemoryBarrier tb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                tb.srcAccessMask = 0;
                tb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                tb.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                tb.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                tb.srcQueueFamilyIndex = tb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                tb.image = tmp;
                tb.subresourceRange = {sub.aspectMask, 0, 1, 0, sub.layerCount};
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                                     nullptr, 1, &tb);
                VkBufferImageCopy r{};
                r.bufferOffset = off;
                r.bufferRowLength = g_exec.row_stride > 0 ? static_cast<std::uint32_t>(g_exec.row_stride / bpb * block) : 0;
                r.bufferImageHeight =
                    g_exec.image_stride > 0 && g_exec.row_stride > 0
                        ? static_cast<std::uint32_t>(g_exec.image_stride / g_exec.row_stride * block)
                        : 0;
                r.imageSubresource = {sub.aspectMask, 0, 0, sub.layerCount};
                r.imageOffset = {0, 0, 0};
                r.imageExtent = {cw, ch, 1};
                vkCmdCopyBufferToImage(cb, p->buffer, tmp, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
                emit_memory_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
                const std::uint32_t log_mw = std::max(1u, t->desc.width >> sub.mipLevel);
                const std::uint32_t log_mh = std::max(1u, t->desc.height >> sub.mipLevel);
                const std::uint32_t phys_mw = std::max(1u, t->vk_width >> sub.mipLevel);
                const std::uint32_t phys_mh = std::max(1u, t->vk_height >> sub.mipLevel);
                const nvn::ScaledRect2D dst_sr =
                    nvn::scale_region_2d(rg.x, rg.y, rg.w, rg.h, log_mw, log_mh, phys_mw, phys_mh);
                if (dst_sr.x1 > dst_sr.x0 && dst_sr.y1 > dst_sr.y0) {
                    VkImageBlit bl{};
                    bl.srcSubresource = {sub.aspectMask, 0, 0, sub.layerCount};
                    bl.srcOffsets[0] = {0, 0, 0};
                    bl.srcOffsets[1] = {static_cast<std::int32_t>(cw), static_cast<std::int32_t>(ch), 1};
                    bl.dstSubresource = sub;
                    bl.dstOffsets[0] = {dst_sr.x0, dst_sr.y0, 0};
                    bl.dstOffsets[1] = {dst_sr.x1, dst_sr.y1, 1};
                    const VkFilter flt = blit_supported(fmt, VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)
                                             ? VK_FILTER_LINEAR
                                             : VK_FILTER_NEAREST;
                    vkCmdBlitImage(cb, tmp, VK_IMAGE_LAYOUT_GENERAL, t->image, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, flt);
                }
                emit_post_transfer_barrier(cb);
                t->contents = true;
                break;
            }
        }
        VkBufferImageCopy r{};
        r.bufferOffset = off;
        r.bufferRowLength = g_exec.row_stride > 0 ? static_cast<std::uint32_t>(g_exec.row_stride / bpb * block) : 0;
        r.bufferImageHeight = g_exec.image_stride > 0 && g_exec.row_stride > 0 ? static_cast<std::uint32_t>(g_exec.image_stride / g_exec.row_stride * block) : 0;
        r.imageSubresource = sub;
        r.imageOffset = {rg.x, rg.y, t->desc.target == kTarget3D ? rg.z : 0};
        r.imageExtent = {cw, ch, t->desc.target == kTarget3D ? static_cast<std::uint32_t>(std::max(1, rg.d)) : 1u};
        end_rendering_if_active(cb);
        emit_pre_transfer_barrier(cb, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdCopyBufferToImage(cb, p->buffer, t->image, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
        emit_post_transfer_barrier(cb);
        t->contents = true;
        break;
    }
    case Op::CopyTextureToBuffer: {  // (src, src view, src region, NVNbufferAddress dst, flags)
        const std::shared_ptr<Texture> sh = (!cmd.rts.empty() && cmd.rts[0]) ? cmd.rts[0] : find_texture(m, x[0]);
        Texture* t = sh.get();
        std::uint64_t off = 0;
        Pool* p = pool_at(x[3], off);
        if (!t || !p || cmd.extra.size() != 3) break;
        upload_contents(c, m, *t);
        const Region rg = region_of(cmd.extra.data());
        if (rg.w <= 0 || rg.h < 0 || rg.d < 0 || rg.x < 0 || rg.y < 0) break;
        const VkFormat fmt = vk_format(t->desc.format);
        const std::uint32_t block = is_compressed(fmt) ? 4u : 1u, bpb = format_bytes(t->desc.format);
        if (!bpb) break;
        const nvn::TextureViewData* sv = (!cmd.rt_views.empty() && cmd.rt_views[0].valid()) ? &cmd.rt_views[0] : nullptr;
        VkImageSubresourceLayers sub = layers_of(*t, rg.z, rg.d, sv);
        if ((sub.aspectMask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) ==
            (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))
            sub.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        const std::uint32_t mw = std::max(1u, t->desc.width >> sub.mipLevel);
        const std::uint32_t mh = (t->desc.target == kTarget1D || t->desc.target == kTarget1DArray) ? 1u : std::max(1u, t->desc.height >> sub.mipLevel);
        if (static_cast<std::uint32_t>(rg.x) >= mw || static_cast<std::uint32_t>(rg.y) >= mh) break;
        const std::uint32_t cw = std::min<std::uint32_t>(static_cast<std::uint32_t>(rg.w), mw - static_cast<std::uint32_t>(rg.x));
        const std::uint32_t ch = std::min<std::uint32_t>(static_cast<std::uint32_t>(std::max(1, rg.h)), mh - static_cast<std::uint32_t>(rg.y));
        const bool is3d = (t->desc.target == kTarget3D);
        const std::uint32_t md = is3d ? std::max(1u, t->desc.depth >> sub.mipLevel) : 1u;
        const std::uint32_t cz = is3d ? static_cast<std::uint32_t>(std::max(0, rg.z)) : 0u;
        if (is3d && cz >= md) break;
        const std::uint32_t cd = is3d ? std::min<std::uint32_t>(static_cast<std::uint32_t>(std::max(1, rg.d)), md - cz) : 1u;
        const std::uint32_t row_blocks = (cw + block - 1) / block;
        const std::uint32_t col_blocks = (ch + block - 1) / block;
        const std::uint64_t row_bytes = g_exec.row_stride > 0 ? static_cast<std::uint64_t>(g_exec.row_stride) : std::uint64_t(row_blocks) * bpb;
        const std::uint64_t slice_bytes = g_exec.image_stride > 0 ? static_cast<std::uint64_t>(g_exec.image_stride) : row_bytes * col_blocks;
        const std::uint32_t slices = is3d ? cd : sub.layerCount;
        const std::uint64_t copy_bytes = (slices > 0 && col_blocks > 0)
            ? std::uint64_t(slices - 1) * slice_bytes + std::uint64_t(col_blocks - 1) * row_bytes + std::uint64_t(row_blocks) * bpb
            : 0;
        if (!copy_bytes || off + copy_bytes > p->size) break;

        VkBufferImageCopy r{};
        r.bufferOffset = off;
        r.bufferRowLength = g_exec.row_stride > 0 ? static_cast<std::uint32_t>(g_exec.row_stride / bpb * block) : 0;
        r.bufferImageHeight = (g_exec.image_stride > 0 && g_exec.row_stride > 0) ? static_cast<std::uint32_t>(g_exec.image_stride / g_exec.row_stride * block) : 0;
        r.imageSubresource = sub;
        r.imageOffset = {rg.x, rg.y, static_cast<std::int32_t>(cz)};
        r.imageExtent = {cw, ch, is3d ? cd : 1u};

        VkImage copy_src_img = t->image;
        if (t->res_scale_q > 4u && t->desc.target == kTarget2D && !is_compressed(fmt) &&
            blit_supported(fmt, VK_FORMAT_FEATURE_BLIT_SRC_BIT) && blit_supported(fmt, VK_FORMAT_FEATURE_BLIT_DST_BIT)) {
            const VkImage tmp = create_temp_image_2d(
                fmt, cw, ch, sub.layerCount, VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                g_exec.temp_images);
            if (tmp) {
                end_rendering_if_active(cb);
                emit_pre_transfer_barrier(cb, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
                VkImageMemoryBarrier tb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                tb.srcAccessMask = 0;
                tb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                tb.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                tb.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                tb.srcQueueFamilyIndex = tb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                tb.image = tmp;
                tb.subresourceRange = {sub.aspectMask, 0, 1, 0, sub.layerCount};
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                                     nullptr, 1, &tb);
                const std::uint32_t phys_mw = std::max(1u, t->vk_width >> sub.mipLevel);
                const std::uint32_t phys_mh = std::max(1u, t->vk_height >> sub.mipLevel);
                const nvn::ScaledRect2D src_sr =
                    nvn::scale_region_2d(rg.x, rg.y, static_cast<std::int32_t>(cw), static_cast<std::int32_t>(ch), mw, mh,
                                         phys_mw, phys_mh);
                VkImageBlit bl{};
                bl.srcSubresource = sub;
                bl.srcOffsets[0] = {src_sr.x0, src_sr.y0, 0};
                bl.srcOffsets[1] = {src_sr.x1, src_sr.y1, 1};
                bl.dstSubresource = {sub.aspectMask, 0, 0, sub.layerCount};
                bl.dstOffsets[0] = {0, 0, 0};
                bl.dstOffsets[1] = {static_cast<std::int32_t>(cw), static_cast<std::int32_t>(ch), 1};
                const VkFilter flt = (!is_depth_stencil(fmt) &&
                                      blit_supported(fmt, VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT))
                                         ? VK_FILTER_LINEAR
                                         : VK_FILTER_NEAREST;
                vkCmdBlitImage(cb, t->image, VK_IMAGE_LAYOUT_GENERAL, tmp, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, flt);
                emit_memory_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
                copy_src_img = tmp;
                r.imageSubresource = {sub.aspectMask, 0, 0, sub.layerCount};
                r.imageOffset = {0, 0, 0};
            } else {
                end_rendering_if_active(cb);
                emit_pre_transfer_barrier(cb, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            }
        } else {
            end_rendering_if_active(cb);
            emit_pre_transfer_barrier(cb, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        }

        vkCmdCopyImageToBuffer(cb, copy_src_img, VK_IMAGE_LAYOUT_GENERAL, p->buffer, 1, &r);
        if (!p->imported) {
            if (const auto ga = nvn::gpu_to_guest(x[3]); ga && m.contains(*ga, copy_bytes)) {
                auto rb = std::make_shared<HostBuffer>();
                if (rb->create(copy_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT)) {
                    VkBufferImageCopy hr = r;
                    hr.bufferOffset = 0;
                    vkCmdCopyImageToBuffer(cb, copy_src_img, VK_IMAGE_LAYOUT_GENERAL, rb->buffer, 1, &hr);
                    g_exec.readbacks.push_back({std::move(rb), *ga, copy_bytes});
                }
            }
        }
        emit_memory_barrier(
            cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            kGraphicsAndTransferStages | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_HOST_BIT,
            kGraphicsAndTransferAccess | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT |
                VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_HOST_READ_BIT);
        g_exec.updated_pool_vas[p->gpu_va] = g_submit_serial;
        g_exec.record_gpu_updated_range(p->gpu_va + r.bufferOffset, copy_bytes, g_submit_serial);
        g_exec.ubo_dirty_mask[0] = g_exec.ubo_dirty_mask[1] = 0x3FFFFu;
        g_exec.cb_ds_dirty = true;
        g_exec.reset_ubo_snap_cache();
        break;
    }
    case Op::CopyTextureToTexture: {  // (src, src view, src region, dst, dst view, dst region, flags)
        const std::shared_ptr<Texture> sh = (!cmd.rts.empty() && cmd.rts[0]) ? cmd.rts[0] : find_texture(m, x[0]);
        const std::shared_ptr<Texture> dh = (cmd.rts.size() >= 2 && cmd.rts[1]) ? cmd.rts[1] : find_texture(m, x[3]);
        Texture *s = sh.get(), *d = dh.get();
        if (!s || !d || cmd.extra.size() != 6) break;
        upload_contents(c, m, *s);
        ensure_image(c, *d);
        const Region a = region_of(cmd.extra.data()), b = region_of(cmd.extra.data() + 3);
        const nvn::TextureViewData* sv = (cmd.rt_views.size() > 0 && cmd.rt_views[0].valid()) ? &cmd.rt_views[0] : nullptr;
        const nvn::TextureViewData* dv = (cmd.rt_views.size() > 1 && cmd.rt_views[1].valid()) ? &cmd.rt_views[1] : nullptr;
        const VkImageSubresourceLayers s_sub = layers_of(*s, a.z, a.d, sv), d_sub = layers_of(*d, b.z, b.d, dv);
        const std::uint32_t sw_log = std::max(1u, s->desc.width >> s_sub.mipLevel);
        const std::uint32_t sh_log = (s->desc.target == kTarget1D || s->desc.target == kTarget1DArray) ? 1u : std::max(1u, s->desc.height >> s_sub.mipLevel);
        const std::uint32_t dw_log = std::max(1u, d->desc.width >> d_sub.mipLevel);
        const std::uint32_t dh_log = (d->desc.target == kTarget1D || d->desc.target == kTarget1DArray) ? 1u : std::max(1u, d->desc.height >> d_sub.mipLevel);
        const std::uint32_t sw_phys = std::max(1u, s->vk_width >> s_sub.mipLevel);
        const std::uint32_t sh_phys = (s->desc.target == kTarget1D || s->desc.target == kTarget1DArray) ? 1u : std::max(1u, s->vk_height >> s_sub.mipLevel);
        const std::uint32_t dw_phys = std::max(1u, d->vk_width >> d_sub.mipLevel);
        const std::uint32_t dh_phys = (d->desc.target == kTarget1D || d->desc.target == kTarget1DArray) ? 1u : std::max(1u, d->vk_height >> d_sub.mipLevel);
        const VkFormat sf = vk_format(s->desc.format), df = vk_format(d->desc.format);
        if (a.w <= 0 || a.h <= 0 || b.w <= 0 || b.h <= 0 || a.x < 0 || a.y < 0 || b.x < 0 || b.y < 0) break;
        if (static_cast<std::uint32_t>(a.x) >= sw_log || static_cast<std::uint32_t>(a.y) >= sh_log ||
            static_cast<std::uint32_t>(b.x) >= dw_log || static_cast<std::uint32_t>(b.y) >= dh_log) break;
        const nvn::ScaledRect2D pa = nvn::scale_region_2d(a.x, a.y, a.w, a.h, sw_log, sh_log, sw_phys, sh_phys);
        const nvn::ScaledRect2D pb = nvn::scale_region_2d(b.x, b.y, b.w, b.h, dw_log, dh_log, dw_phys, dh_phys);
        const std::int32_t paw = pa.x1 - pa.x0, pah = pa.y1 - pa.y0;
        const std::int32_t pbw = pb.x1 - pb.x0, pbh = pb.y1 - pb.y0;
        if (paw <= 0 || pah <= 0 || pbw <= 0 || pbh <= 0) break;
        const std::uint32_t lc = std::min(s_sub.layerCount, d_sub.layerCount);
        const VkImageSubresourceLayers s_sub_m{s_sub.aspectMask, s_sub.mipLevel, s_sub.baseArrayLayer, lc};
        const VkImageSubresourceLayers d_sub_m{d_sub.aspectMask, d_sub.mipLevel, d_sub.baseArrayLayer, lc};
        if (paw == pbw && pah == pbh && sf == df) {
            VkImageCopy r{};
            r.srcSubresource = s_sub_m, r.dstSubresource = d_sub_m;
            r.srcOffset = {pa.x0, pa.y0, 0}, r.dstOffset = {pb.x0, pb.y0, 0};
            r.extent = {static_cast<std::uint32_t>(paw), static_cast<std::uint32_t>(pah), 1};
            end_rendering_if_active(cb);
            emit_pre_transfer_barrier(cb, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            vkCmdCopyImage(cb, s->image, VK_IMAGE_LAYOUT_GENERAL, d->image, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
            emit_post_transfer_barrier(cb);
        } else if (blit_supported(sf, VK_FORMAT_FEATURE_BLIT_SRC_BIT) && blit_supported(df, VK_FORMAT_FEATURE_BLIT_DST_BIT) &&
                   aspect_of(sf) == aspect_of(df)) {
            VkImageBlit r{};
            r.srcSubresource = s_sub_m, r.dstSubresource = d_sub_m;
            r.srcOffsets[0] = {pa.x0, pa.y0, 0}, r.srcOffsets[1] = {pa.x1, pa.y1, 1};
            r.dstOffsets[0] = {pb.x0, pb.y0, 0}, r.dstOffsets[1] = {pb.x1, pb.y1, 1};
            const VkFilter flt = (!is_depth_stencil(sf) &&
                                  blit_supported(sf, VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT))
                                     ? VK_FILTER_LINEAR
                                     : VK_FILTER_NEAREST;
            end_rendering_if_active(cb);
            emit_pre_transfer_barrier(cb, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            vkCmdBlitImage(cb, s->image, VK_IMAGE_LAYOUT_GENERAL, d->image, VK_IMAGE_LAYOUT_GENERAL, 1, &r, flt);
            emit_post_transfer_barrier(cb);
        } else if (sf == df && std::abs(paw - pbw) <= 1 && std::abs(pah - pbh) <= 1) {
            // Same format, extents off by one texel from scaled rounding, format not blittable: copy the overlap.
            VkImageCopy r{};
            r.srcSubresource = s_sub_m, r.dstSubresource = d_sub_m;
            r.srcOffset = {pa.x0, pa.y0, 0}, r.dstOffset = {pb.x0, pb.y0, 0};
            r.extent = {static_cast<std::uint32_t>(std::min(paw, pbw)), static_cast<std::uint32_t>(std::min(pah, pbh)), 1};
            end_rendering_if_active(cb);
            emit_pre_transfer_barrier(cb, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            vkCmdCopyImage(cb, s->image, VK_IMAGE_LAYOUT_GENERAL, d->image, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
            emit_post_transfer_barrier(cb);
        }
        d->contents = true;
        break;
    }
    case Op::SetCopyRowStride: g_exec.row_stride = static_cast<std::int64_t>(x[0]); break;
    case Op::SetCopyImageStride: g_exec.image_stride = static_cast<std::int64_t>(x[0]); break;
    case Op::SetTexturePool:
        if (g_exec.texture_pool != x[0]) {
            g_exec.texture_pool = x[0];
            g_exec.cached_tex_pool_valid = false;
            g_exec.cb_ds_dirty = true;
        }
        break;
    case Op::SetSamplerPool:
        if (g_exec.sampler_pool != x[0]) {
            g_exec.sampler_pool = x[0];
            g_exec.cached_samp_pool_valid = false;
            g_exec.cb_ds_dirty = true;
        }
        break;
    case Op::BindTexture:
        if (x[0] < 2 && x[1] < shader::kMaxTexSlots) {
            const std::uint32_t bit = 1u << x[1];
            if (g_exec.textures[x[0]][x[1]] != x[2] || !(g_exec.tex_bound_mask[x[0]] & bit)) {
                g_exec.textures[x[0]][x[1]] = x[2];
                g_exec.tex_bound_mask[x[0]] |= bit;
                g_exec.cb_ds_dirty = true;
            }
        }
        break;
    case Op::BindTextures:
        if (x[0] < 2) {
            const std::uint32_t st = static_cast<std::uint32_t>(x[0]);
            const std::uint32_t first = static_cast<std::uint32_t>(x[1]);
            for (std::size_t i = 0; i < cmd.extra.size() && first + i < shader::kMaxTexSlots; ++i) {
                const std::uint32_t slot = first + static_cast<std::uint32_t>(i);
                const std::uint32_t bit = 1u << slot;
                if (g_exec.textures[st][slot] != cmd.extra[i] || !(g_exec.tex_bound_mask[st] & bit)) {
                    g_exec.textures[st][slot] = cmd.extra[i];
                    g_exec.tex_bound_mask[st] |= bit;
                    g_exec.cb_ds_dirty = true;
                }
            }
        }
        break;
    case Op::BindProgram:
        if (g_exec.program != x[0]) {
            g_exec.program = x[0];
            g_exec.pipeline_dirty = true;
        }
        nvn::note_program_bind(x[0]);
        break;
    case Op::BindUniformBuffer:
        if (x[0] < 2 && 3 + x[1] < shader::kNumBanks) {
            const std::uint32_t bank = static_cast<std::uint32_t>(3 + x[1]);
            auto& u = g_exec.ubos[x[0]][bank];
            if (u.va != x[2] || u.size != x[3]) {
                u = {x[2], x[3]};
                g_exec.ubo_dirty_mask[x[0]] |= (1u << bank);
                g_exec.cb_ds_dirty = true;
            }
        }
        break;
    case Op::BindStorageBuffer:
        if (x[0] < 2 && x[1] < 16) {
            auto& s = g_exec.ssbos[x[0]][x[1]];
            if (s.va != x[2] || s.size != x[3]) {
                s = {x[2], x[3]};
                g_exec.ssbo_dirty[x[0]] = true;
                g_exec.cb_ds_dirty = true;
            }
        }
        break;
    case Op::UpdateUniformBuffer: {
        if (!cmd.bytes.empty()) {
            std::uint64_t off = 0;
            if (Pool* p = pool_at(x[0] + x[2], off); p && off + cmd.bytes.size() <= p->size) {
                end_rendering_if_active(cb);
                VkMemoryBarrier pre{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                pre.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                pre.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &pre, 0, nullptr, 0,
                                     nullptr);
                if ((off & 3) == 0 && (cmd.bytes.size() & 3) == 0 && cmd.bytes.size() <= 65536) {
                    vkCmdUpdateBuffer(cb, p->buffer, off, cmd.bytes.size(), cmd.bytes.data());
                } else {
                    void* dst = nullptr;
                    const std::uint64_t roff = alloc_ubo_ring(cmd.bytes.size(), 16, dst);
                    if (roff != UINT64_MAX) {
                        std::memcpy(dst, cmd.bytes.data(), cmd.bytes.size());
                        const VkBufferCopy cr{roff, off, cmd.bytes.size()};
                        vkCmdCopyBuffer(cb, g_pipe.ubo_ring.buffer, p->buffer, 1, &cr);
                    }
                }
                VkMemoryBarrier post{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                post.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                post.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &post, 0, nullptr, 0,
                                     nullptr);
                g_exec.updated_pool_vas[p->gpu_va] = g_submit_serial;
                g_exec.record_gpu_updated_range(p->gpu_va + off, cmd.bytes.size(), g_submit_serial);
                g_exec.ubo_dirty_mask[0] = g_exec.ubo_dirty_mask[1] = 0x3FFFFu;
                g_exec.cb_ds_dirty = true;
                g_exec.reset_ubo_snap_cache();
            } else if (const auto ga = nvn::gpu_to_guest(x[0] + x[2]); ga && m.contains(*ga, cmd.bytes.size())) {
                std::memcpy(m.host(*ga), cmd.bytes.data(), cmd.bytes.size());
                g_exec.ubo_dirty_mask[0] = g_exec.ubo_dirty_mask[1] = 0x3FFFFu;
                g_exec.cb_ds_dirty = true;
                g_exec.reset_ubo_snap_cache();
            }
        }
        break;
    }
    case Op::BindVertexBuffer:
        if (x[0] < 16) {
            auto& v = g_exec.vbos[x[0]];
            if (v.va != x[1] || v.size != x[2]) {
                v = {x[1], x[2]};
                g_exec.vbo_dirty_mask |= (1u << x[0]);
            }
        }
        break;
    case Op::BindVertexBuffers:
        for (std::uint64_t i = 0; i < x[1] && x[0] + i < 16 && i * 2 + 1 < cmd.extra.size(); ++i) {
            const std::uint32_t slot = static_cast<std::uint32_t>(x[0] + i);
            auto& v = g_exec.vbos[slot];
            if (v.va != cmd.extra[i * 2] || v.size != cmd.extra[i * 2 + 1]) {
                v = {cmd.extra[i * 2], cmd.extra[i * 2 + 1]};
                g_exec.vbo_dirty_mask |= (1u << slot);
            }
        }
        break;
    case Op::BindVertexAttribState:
        if (!vec_equal(g_exec.vertex_attribs, cmd.vattribs)) {
            g_exec.vertex_attribs = cmd.vattribs;
            g_exec.vertex_layout_dirty = true;
            g_exec.pipeline_dirty = true;
        }
        break;
    case Op::BindVertexStreamState:
        if (!vec_equal(g_exec.vertex_streams, cmd.vstreams)) {
            g_exec.vertex_streams = cmd.vstreams;
            g_exec.vertex_layout_dirty = true;
            g_exec.pipeline_dirty = true;
        }
        break;
    case Op::BindBlendState: {
        const std::uint32_t target = cmd.state ? (cmd.state->blend.target & 7u) : 0u;
        if (g_exec.blend_states[target] != cmd.state) {
            g_exec.blend_states[target] = cmd.state;
            g_exec.pipeline_dirty = true;
        }
        break;
    }
    case Op::BindColorState:
        if (g_exec.color_state != cmd.state) {
            g_exec.color_state = cmd.state;
            g_exec.pipeline_dirty = true;
        }
        break;
    case Op::BindChannelMaskState:
        if (g_exec.channel_mask_state != cmd.state) {
            g_exec.channel_mask_state = cmd.state;
            g_exec.pipeline_dirty = true;
        }
        break;
    case Op::BindDepthStencilState:
        if (g_exec.depth_stencil_state != cmd.state) {
            g_exec.depth_stencil_state = cmd.state;
            g_exec.pipeline_dirty = true;
        }
        break;
    case Op::BindPolygonState:
        if (g_exec.polygon_state != cmd.state) {
            g_exec.polygon_state = cmd.state;
            g_exec.pipeline_dirty = true;
        }
        break;
    case Op::SetPolygonOffsetClamp:
        g_exec.depth_bias_factor = as_f32(cmd.v[0]);
        g_exec.depth_bias_units = as_f32(cmd.v[1]);
        g_exec.depth_bias_clamp = as_f32(cmd.v[2]);
        g_exec.cb_dyn_dirty |= 0x40u;
        break;
    case Op::SetBlendColor:
        if (cmd.extra.size() == 2) {
            std::memcpy(g_exec.blend_color, cmd.extra.data(), sizeof g_exec.blend_color);
            g_exec.cb_dyn_dirty |= 0x4u;
        }
        break;
    case Op::SetStencilValueMask:
        if (x[0] & 1) g_exec.stencil_val_mask[0] = static_cast<std::uint32_t>(x[1] & 0xff);
        if (x[0] & 2) g_exec.stencil_val_mask[1] = static_cast<std::uint32_t>(x[1] & 0xff);
        g_exec.cb_dyn_dirty |= 0x8u;
        break;
    case Op::SetStencilMask:
        if (x[0] & 1) g_exec.stencil_wmask[0] = static_cast<std::uint32_t>(x[1] & 0xff);
        if (x[0] & 2) g_exec.stencil_wmask[1] = static_cast<std::uint32_t>(x[1] & 0xff);
        g_exec.cb_dyn_dirty |= 0x10u;
        break;
    case Op::SetStencilRef:
        if (x[0] & 1) g_exec.stencil_ref[0] = static_cast<std::uint32_t>(x[1] & 0xff);
        if (x[0] & 2) g_exec.stencil_ref[1] = static_cast<std::uint32_t>(x[1] & 0xff);
        g_exec.cb_dyn_dirty |= 0x20u;
        break;
    case Op::ResetCounter:
        if (x[0] == 1) g_exec.samples_passed = 0;
        break;
    case Op::ReportCounter:
        if (const auto ga = nvn::gpu_to_guest(x[1]); ga && m.contains(*ga, 16)) {
            const std::uint64_t val = (x[0] == 1) ? g_exec.samples_passed : 0;
            const std::uint64_t ts = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
            m.write<std::uint64_t>(*ga, val);
            m.write<std::uint64_t>(*ga + 8, ts);
        }
        break;
    case Op::FenceSync:
        if (x[0]) g_syncs[x[0]] = {true, g_submit_serial};
        break;
    case Op::Barrier: {
        end_rendering_if_active(cb);
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
        break;
    }
    case Op::CallCommands: {  // nested lists (the frame list calls the scene lists): replayed in place
        const bool push_3d = (cmd.vr_layer_kind == 1u);
        const bool push_hud = (cmd.vr_layer_kind == 2u);
        if (push_3d) ++g_exec.vr_3d_depth;
        if (push_hud) ++g_exec.vr_hud_depth;
        for (const std::uint64_t handle : cmd.extra) {
            const std::shared_ptr<CmdList> keep = mark_list_used(handle, false);
            if (!keep) {
                static int missing = 0;
                if (missing++ < 8) log("nvn: CallCommands with an unknown command handle %llu", static_cast<unsigned long long>(handle));
                continue;
            }
            if (depth < 8) execute_list(c, m, cb, *keep, depth + 1);
        }
        if (push_hud) --g_exec.vr_hud_depth;
        if (push_3d) --g_exec.vr_3d_depth;
        break;
    }
    case Op::Draw:
        ++g_exec.submit_draw_count;
        g_exec.samples_passed += 64;
        nvn::note_draw(m);
        if (g_debug_view) {
            end_rendering_if_active(cb);
            debug_view_draw(c, m, cb);
        } else {
            draw_real(c, m, cb, cmd);
        }
        break;
    case Op::Other: break;
    }
}

void execute_list(GuestContext& c, GuestMemory& m, VkCommandBuffer cb, const CmdList& list, int depth) {
    g_exec.submit_cmd_count += list.cmds.size();
    for (const Command& cmd : list.cmds) {
        ++g_submitted_counts[cmd.name_id];
        execute(c, m, cb, cmd, depth);
    }
}

void sync_live_res_scale(GuestContext& c, GuestMemory& m) {
    const std::uint32_t want = effective_res_scale_q();
    if (g_active_res_scale_q == 0) {
        g_active_res_scale_q = want;
        return;
    }
    if (g_active_res_scale_q == want) return;
    if (g_present_in_flight.load(std::memory_order_acquire) > 0) return;
    auto& vc = context();
    {
        std::lock_guard<std::mutex> qlk(vk::queue_mutex());
        vkDeviceWaitIdle(vc.device);
    }
    mark_all_frames_idle(&m);
    g_active_res_scale_q = want;

    std::unordered_set<Texture*> seen;
    std::vector<Texture*> to_resize;
    auto consider = [&](Texture* t) {
        if (!t || !t->image || !seen.insert(t).second) return;
        if (can_scale_texture(*t)) to_resize.push_back(t);
    };
    for (const auto& [_, sp] : g_textures) consider(sp.get());
    for (const auto& [_, sp] : g_tex_by_id) consider(sp.get());
    for (const auto& [_, sp] : g_pool_textures) consider(sp.get());
    for (const auto& [_, tbl] : g_tex_slots) {
        for (const auto& s : tbl.flat) consider(s.tex_ptr.get());
        for (const auto& [__, s] : tbl.extra) consider(s.tex_ptr.get());
    }
    for (const auto& rt : g_exec.color_tex) consider(rt.get());
    consider(g_exec.depth_tex.get());

    const std::uint32_t max_img_dim = vc.props.limits.maxImageDimension2D ? vc.props.limits.maxImageDimension2D : 16384u;
    for (Texture* t : to_resize) {
        const std::uint32_t nw = nvn::scale_dimension_q(t->desc.width, want, max_img_dim);
        const std::uint32_t nh =
            (t->desc.target == kTarget1D || t->desc.target == kTarget1DArray)
                ? 1u
                : nvn::scale_dimension_q(t->desc.height, want, max_img_dim);
        if (nw == t->vk_width && nh == t->vk_height && t->res_scale_q == want) continue;

        const VkImage old_img = t->image;
        const VkDeviceMemory old_mem = t->memory;
        const std::uint32_t old_w = t->vk_width, old_h = t->vk_height;
        auto old_views = std::move(t->views);
        t->views.clear();
        t->image = VK_NULL_HANDLE;
        t->memory = VK_NULL_HANDLE;
        t->layout = VK_IMAGE_LAYOUT_UNDEFINED;

        ensure_image(c, *t);
        const VkFormat fmt = vk_format(t->desc.format);
        if (t->contents && old_img && !is_depth_stencil(fmt) && !is_compressed(fmt) &&
            blit_supported(fmt, VK_FORMAT_FEATURE_BLIT_SRC_BIT) && blit_supported(fmt, VK_FORMAT_FEATURE_BLIT_DST_BIT)) {
            const std::uint32_t layers = t->vk_layers;
            vc.one_shot([&](VkCommandBuffer cb) {
                VkImageBlit bl{};
                bl.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers};
                bl.srcOffsets[1] = {static_cast<std::int32_t>(old_w), static_cast<std::int32_t>(old_h), 1};
                bl.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers};
                bl.dstOffsets[1] = {static_cast<std::int32_t>(t->vk_width), static_cast<std::int32_t>(t->vk_height), 1};
                const VkFilter flt = blit_supported(fmt, VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)
                                         ? VK_FILTER_LINEAR
                                         : VK_FILTER_NEAREST;
                vkCmdBlitImage(cb, old_img, VK_IMAGE_LAYOUT_GENERAL, t->image, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, flt);
            });
        }
        for (const auto& [_, v] : old_views)
            if (v) vkDestroyImageView(vc.device, v, nullptr);
        if (old_img) vkDestroyImage(vc.device, old_img, nullptr);
        if (old_mem) vkFreeMemory(vc.device, old_mem, nullptr);
    }
    invalidate_all_tex_slot_views();
    g_exec.rt_dirty = true;
    g_exec.pipeline_dirty = true;
    g_exec.cb_dyn_dirty |= 0x3u;
    log("nvn: live resolution scale updated to %s (%u/4x, resized %zu targets)",
        resolution_scale_to_string(host_resolution_scale()), want, to_resize.size());
}

// void nvnQueueSubmitCommands(queue, int count, const NVNcommandHandle* handles)
void queue_submit(GuestContext& c, GuestMemory& m) {
    const std::uint64_t n = static_cast<std::uint32_t>(c.x[1]);
    if (n > 64 || !m.contains(c.x[2], n * 8)) fail(c, "SubmitCommands with a bad handle list");
    nvn::Stats& st = nvn::stats();
    ++st.submits;
    ++g_submit_serial;
    g_exec.readbacks.clear();
    g_exec.temp_images.clear();
    auto& vc = context();
    ensure_pipe_infra(c);
    sync_live_res_scale(c, m);

    using Clock = std::chrono::steady_clock;
    const auto t_sub0 = Clock::now();
    const std::uint32_t slot_idx = static_cast<std::uint32_t>(g_pipe.ring.next_slot());
    g_pipe.active_slot = slot_idx;
    auto& slot = g_pipe.frames[slot_idx];
    const auto t_wait0 = Clock::now();
    wait_frame_slot(c, &m, slot_idx);
    poll_completed_frames(&m);
    const auto t_wait1 = Clock::now();

    vkResetFences(vc.device, 1, &slot.fence);
    vkResetDescriptorPool(vc.device, slot.desc_pool, 0);
    slot.ds_batch_pos = 0;
    slot.ds_batch_cnt = 0;
    slot.ubo.reset();
    slot.upload.reset();
    slot.setup_has_cmds = false;
    for (auto it = g_exec.updated_pool_vas.begin(); it != g_exec.updated_pool_vas.end();) {
        std::uint64_t dummy_off = 0;
        const Pool* p = find_pool_range(it->first, dummy_off);
        if (!p || (p->imported && it->second <= g_pipe.ring.completed_serial))
            it = g_exec.updated_pool_vas.erase(it);
        else
            ++it;
    }
    std::erase_if(g_exec.gpu_updated_ranges, [&](const ExecState::GpuUpdatedRange& r) {
        return r.submit_serial <= g_pipe.ring.completed_serial;
    });
    g_exec.reset_ubo_snap_cache();

    VkCommandBuffer cb = slot.cb;
    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
    if (g_submit_serial > 1) {
        // Asynchronous GPU-to-GPU barrier across consecutive submits on vc.queue so Eye 1 safely reuses
        // shared render targets / dynamic textures and reads Eye 0's shadow maps with zero wait_gpu_idle().
        VkMemoryBarrier inter_sub{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        inter_sub.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        inter_sub.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1,
                             &inter_sub, 0, nullptr, 0, nullptr);
    }
    g_exec.cb_bound_pipe = VK_NULL_HANDLE;
    g_exec.cb_dyn_dirty = 0x7Fu;
    g_exec.cb_has_last_vp = false;
    g_exec.cb_has_last_sc = false;
    g_exec.ubo_dirty_mask[0] = g_exec.ubo_dirty_mask[1] = 0x3FFFFu;
    g_exec.ssbo_dirty[0] = g_exec.ssbo_dirty[1] = true;
    g_exec.cb_bound_ds = VK_NULL_HANDLE;
    g_exec.cb_ds_dirty = true;
    g_exec.cb_ds_prog = nullptr;
    g_exec.cb_ds_num_sampled = 0;
    g_exec.vbo_dirty_mask = 0xFFFFu;
    g_exec.cb_last_num_vbinds = 0;
    g_exec.cb_last_dummy_vbo_slot = -2;
    g_exec.cb_last_ibuf = VK_NULL_HANDLE;
    g_exec.submit_cmd_count = 0;
    g_exec.submit_draw_count = 0;
    const auto t_rec0 = Clock::now();
    {
        struct SubmitSlotGuard {
            explicit SubmitSlotGuard(PipeInfra::FrameSlot* s) { g_active_submit_slot = s; }
            ~SubmitSlotGuard() { g_active_submit_slot = nullptr; }
        } slot_guard(&slot);
        for (std::uint64_t i = 0; i < n; ++i) {
            const std::uint64_t handle = m.read<std::uint64_t>(c.x[2] + i * 8);
            const std::shared_ptr<CmdList> keep = mark_list_used(handle, true);  // held while it runs
            if (!keep) {
                static int missing = 0;
                if (missing++ < 8) log("nvn: SubmitCommands with an unknown command handle 0x%llx (%llu recorded so far, %zu kept)", static_cast<unsigned long long>(handle),
                                       static_cast<unsigned long long>(g_next_handle - 1), g_lists.size());
                continue;
            }
            const CmdList& list = *keep;
            execute_list(c, m, cb, list, 0);
            st.submitted_dispatches += list.dispatches;
        }
    }
    st.submitted_commands += g_exec.submit_cmd_count;
    st.submitted_draws += g_exec.submit_draw_count;
    end_rendering_if_active(cb);
    VkCommandBuffer cbs[2];
    std::uint32_t cb_count = 0;
    VkResult r_setup_end = VK_SUCCESS;
    if (slot.setup_has_cmds) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(slot.setup_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb,
                             0, nullptr, 0, nullptr);
        r_setup_end = vkEndCommandBuffer(slot.setup_cb);
        cbs[cb_count++] = slot.setup_cb;
    }
    const VkResult r_end = vkEndCommandBuffer(cb);
    cbs[cb_count++] = cb;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = cb_count;
    si.pCommandBuffers = cbs;
    VkResult r_sub = (r_setup_end == VK_SUCCESS) ? r_end : r_setup_end;
    if (r_setup_end == VK_SUCCESS && r_end == VK_SUCCESS) {
        std::lock_guard<std::mutex> qlk(vk::queue_mutex());
        r_sub = vkQueueSubmit(vc.queue, 1, &si, slot.fence);
    }
    if (r_sub == VK_SUCCESS) g_pipe.ring.mark_submitted(slot_idx, g_submit_serial);
    const auto t_sub1 = Clock::now();

    slot.readbacks = std::move(g_exec.readbacks);
    g_exec.readbacks.clear();
    slot.temp_images = std::move(g_exec.temp_images);
    g_exec.temp_images.clear();
    if (r_sub == VK_SUCCESS && !slot.readbacks.empty()) wait_frame_slot(c, &m, slot_idx);

    const std::uint64_t sub_total_ns =
        static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t_sub1 - t_sub0).count());
    const std::uint64_t sub_wait_ns =
        static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t_wait1 - t_wait0).count());
    const std::uint64_t sub_rec_ns =
        static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t_sub1 - t_rec0).count());
    g_perf.submit_ns.fetch_add(sub_total_ns, std::memory_order_relaxed);
    g_perf.submit_wait_ns.fetch_add(sub_wait_ns, std::memory_order_relaxed);
    g_perf.submit_rec_ns.fetch_add(sub_rec_ns, std::memory_order_relaxed);
    g_perf.submit_calls.fetch_add(1u, std::memory_order_relaxed);

    if (g_nvn_profile) {
        g_perf.f_submit_ns += sub_total_ns;
        const double total_ms = static_cast<double>(sub_total_ns) / 1e6;
        const double wait_ms = static_cast<double>(sub_wait_ns) / 1e6;
        const double rec_ms = static_cast<double>(sub_rec_ns) / 1e6;
        g_prof_rec_ns += sub_rec_ns;
        g_prof_gpu_ns += sub_wait_ns;
        ++g_prof_submits;
        log_nvn_slow_op("submit", total_ms, wait_ms, rec_ms);
    }
    auto prune_lru = [](std::list<std::uint64_t>& lru, std::uint64_t max_age) {
        while (!lru.empty()) {
            const std::uint64_t fh = lru.front();
            const auto lit = g_lists.find(fh);
            if (lit == g_lists.end()) {
                lru.pop_front();
                continue;
            }
            if (g_submit_serial - lit->second.last_used_submit <= max_age) break;
            erase_stored_list(fh);
        }
    };
    prune_lru(g_transient_top_lru, 32);
    if (r_sub != VK_SUCCESS) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "vkQueueSubmit failed (end=%d submit=%d)",
                      static_cast<int>(r_end), static_cast<int>(r_sub));
        fail(c, buf);
    }
}

void queue_finish(GuestContext&, GuestMemory& m) {
    {
        std::lock_guard<std::mutex> qlk(vk::queue_mutex());
        vkQueueWaitIdle(context().queue);
    }
    mark_all_frames_idle(&m);
}

void perf_on_present(std::uint64_t n, std::uint64_t present_call_ns) {
    using Clock = std::chrono::steady_clock;
    static Clock::time_point last = Clock::now();
    static std::uint64_t win_frame_ns = 0, win_frames = 0;
    static std::uint32_t slow_frame_logs = 0;

    const auto now = Clock::now();
    const std::uint64_t dt_ns =
        (n > 1) ? static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - last).count()) : 0ull;
    last = now;

    g_perf.present_ns.fetch_add(present_call_ns, std::memory_order_relaxed);
    if (n > 1) {
        win_frame_ns += dt_ns;
        ++win_frames;
    }

    if (g_nvn_profile) {
        g_perf.f_present_ns += present_call_ns;
        const double dt_ms = static_cast<double>(dt_ns) / 1e6;
        if (n > 1 && dt_ms >= 100.0 && slow_frame_logs++ < 15u) {
            const std::uint64_t maps_now = nvn::stats().map_calls.load(std::memory_order_relaxed);
            const std::uint64_t maps_delta = maps_now - g_perf.f_map_base;
            log("nvn slow frame #%llu: dt=%.1fms submit=%.2fms present=%.2fms ensureImg=%.2fms(%llu) writeTex=%.2fms(%llu) "
                "poolFin=%.2fms(%llu) texInit=%llu texFin=%llu(%.2fms) texCmp=%llu texReg=%llu maps=%llu | "
                "tex=%zu tex_id=%zu pool_tex=%zu pools=%zu",
                static_cast<unsigned long long>(n), dt_ms, static_cast<double>(g_perf.f_submit_ns) / 1e6,
                static_cast<double>(g_perf.f_present_ns) / 1e6, static_cast<double>(g_perf.f_ensure_img_ns) / 1e6,
                static_cast<unsigned long long>(g_perf.f_ensure_img_cnt), static_cast<double>(g_perf.f_write_texels_ns) / 1e6,
                static_cast<unsigned long long>(g_perf.f_write_texels_cnt), static_cast<double>(g_perf.f_pool_fin_ns) / 1e6,
                static_cast<unsigned long long>(g_perf.f_pool_fin_cnt), static_cast<unsigned long long>(g_perf.f_tex_init_cnt),
                static_cast<unsigned long long>(g_perf.f_tex_fin_cnt), static_cast<double>(g_perf.f_tex_fin_ns) / 1e6,
                static_cast<unsigned long long>(g_perf.f_tex_cmp_cnt), static_cast<unsigned long long>(g_perf.f_tex_reg_cnt),
                static_cast<unsigned long long>(maps_delta), g_textures.size(), g_tex_by_id.size(), g_pool_textures.size(),
                g_pools.size());
        }
        g_perf.f_submit_ns = g_perf.f_present_ns = g_perf.f_ensure_img_ns = g_perf.f_upload_ns = g_perf.f_write_texels_ns = 0;
        g_perf.f_shader_ns = g_perf.f_pipe_ns = g_perf.f_pool_fin_ns = g_perf.f_tex_fin_ns = 0;
        g_perf.f_ensure_img_cnt = g_perf.f_upload_cnt = g_perf.f_write_texels_cnt = g_perf.f_shader_cnt = g_perf.f_pipe_cnt = 0;
        g_perf.f_tex_init_cnt = g_perf.f_tex_fin_cnt = g_perf.f_tex_cmp_cnt = g_perf.f_tex_reg_cnt = g_perf.f_pool_fin_cnt = 0;
        g_perf.f_buf_init_cnt = g_perf.f_buf_res_cnt = 0;
        g_perf.f_map_base = nvn::stats().map_calls.load(std::memory_order_relaxed);
    }

    if (n % 60 == 0 && win_frames > 0) {
        const double f = static_cast<double>(win_frames);
        const std::uint64_t sub_ns = g_perf.submit_ns.exchange(0, std::memory_order_relaxed);
        const std::uint64_t sub_w_ns = g_perf.submit_wait_ns.exchange(0, std::memory_order_relaxed);
        const std::uint64_t sub_r_ns = g_perf.submit_rec_ns.exchange(0, std::memory_order_relaxed);
        const std::uint64_t sub_n = g_perf.submit_calls.exchange(0, std::memory_order_relaxed);
        const std::uint64_t idle_ns = g_perf.wait_idle_ns.exchange(0, std::memory_order_relaxed);
        const std::uint64_t idle_n = g_perf.wait_idle_calls.exchange(0, std::memory_order_relaxed);
        const std::uint64_t xrw_ns = g_perf.xr_wait_ns.exchange(0, std::memory_order_relaxed);
        const std::uint64_t xrw_n = g_perf.xr_wait_calls.exchange(0, std::memory_order_relaxed);
        const std::uint64_t pres_ns = g_perf.present_ns.exchange(0, std::memory_order_relaxed);
        const std::uint64_t stereo_n = g_perf.stereo_frames.exchange(0, std::memory_order_relaxed);
        const std::uint64_t stereo_iv_ns = g_perf.stereo_interval_ns.exchange(0, std::memory_order_relaxed);
        const std::uint64_t stereo_iv_n = g_perf.stereo_interval_count.exchange(0, std::memory_order_relaxed);
        const std::uint64_t stereo_e0_ns = g_perf.stereo_eye0_ns.exchange(0, std::memory_order_relaxed);
        const std::uint64_t stereo_e1_ns = g_perf.stereo_eye1_ns.exchange(0, std::memory_order_relaxed);
        if (stereo_n > 0) {
            const double sf = static_cast<double>(stereo_n);
            const double stereo_ms =
                (stereo_iv_n > 0 && stereo_iv_ns > 0)
                    ? ((static_cast<double>(stereo_iv_ns) / 1e6) / static_cast<double>(stereo_iv_n))
                    : ((static_cast<double>(win_frame_ns) / 1e6) / sf);
            const double stereo_fps = stereo_ms > 0.0 ? 1000.0 / stereo_ms : 0.0;
            log("perf (60p/%llus, #%llu): stereoFrameMs=%.2fms (stereoFPS=%.1f) eye0_ms=%.2f eye1_ms=%.2f "
                "submit=%.2fms (wait=%.2f rec=%.2f n=%llu) wait_gpu_idle=%.2fms (n=%llu) "
                "xrWaitFrame=%.2fms (n=%llu) present=%.2fms",
                static_cast<unsigned long long>(stereo_n), static_cast<unsigned long long>(n), stereo_ms, stereo_fps,
                (static_cast<double>(stereo_e0_ns) / 1e6) / sf, (static_cast<double>(stereo_e1_ns) / 1e6) / sf,
                (static_cast<double>(sub_ns) / 1e6) / sf, (static_cast<double>(sub_w_ns) / 1e6) / sf,
                (static_cast<double>(sub_r_ns) / 1e6) / sf, static_cast<unsigned long long>(sub_n),
                (static_cast<double>(idle_ns) / 1e6) / sf, static_cast<unsigned long long>(idle_n),
                (static_cast<double>(xrw_ns) / 1e6) / sf, static_cast<unsigned long long>(xrw_n),
                (static_cast<double>(pres_ns) / 1e6) / sf);
        } else {
            const double frame_ms = (static_cast<double>(win_frame_ns) / 1e6) / f;
            const double fps = frame_ms > 0.0 ? 1000.0 / frame_ms : 0.0;
            log("perf (60f, #%llu): frame=%.2fms (%.1f FPS) submit=%.2fms (wait=%.2f rec=%.2f n=%llu) "
                "wait_gpu_idle=%.2fms (n=%llu) xrWaitFrame=%.2fms (n=%llu) present=%.2fms",
                static_cast<unsigned long long>(n), frame_ms, fps,
                (static_cast<double>(sub_ns) / 1e6) / f, (static_cast<double>(sub_w_ns) / 1e6) / f,
                (static_cast<double>(sub_r_ns) / 1e6) / f, static_cast<unsigned long long>(sub_n),
                (static_cast<double>(idle_ns) / 1e6) / f, static_cast<unsigned long long>(idle_n),
                (static_cast<double>(xrw_ns) / 1e6) / f, static_cast<unsigned long long>(xrw_n),
                (static_cast<double>(pres_ns) / 1e6) / f);
        }
        win_frame_ns = 0;
        win_frames = 0;
    }
}

void profile_on_present(std::uint64_t n) {
    using Clock = std::chrono::steady_clock;
    static Clock::time_point last = Clock::now();
    static std::uint64_t frame_ns = 0, frames = 0;
    const auto now = Clock::now();
    if (n > 1) {
        frame_ns += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - last).count());
        ++frames;
    }
    last = now;
    if (n % 300 == 0 && frames > 0) {
        const double f = static_cast<double>(frames);
        const double ms = (static_cast<double>(frame_ns) / 1e6) / f;
        const double fps = ms > 0.0 ? 1000.0 / ms : 0.0;
        const double rec_ms = (static_cast<double>(g_prof_rec_ns) / 1e6) / f;
        const double gpu_ms = (static_cast<double>(g_prof_gpu_ns) / 1e6) / f;
        log("nvn profile (#%llu): frame=%.2fms (%.1f FPS) cpu_rec=%.2fms/f gpu_wait=%.2fms/f submits=%llu | lists=%zu (top=%zu sub=%zu) pipes=%zu tex=%zu tex_id=%zu pool_tex=%zu",
            static_cast<unsigned long long>(n), ms, fps, rec_ms, gpu_ms,
            static_cast<unsigned long long>(g_prof_submits),
            g_lists.size(), g_transient_top_lru.size(), g_transient_sub_lru.size(),
            g_pipe.pipelines.size(), g_textures.size(), g_tex_by_id.size(), g_pool_textures.size());
        frame_ns = 0;
        frames = 0;
        g_prof_rec_ns = 0;
        g_prof_gpu_ns = 0;
        g_prof_submits = 0;
    }
}

}  // namespace

namespace nvn {
std::optional<GuestAddr> gpu_to_guest(std::uint64_t va) {
    std::uint64_t off = 0;
    const Pool* p = find_pool_range(va, off);
    if (!p) return std::nullopt;
    if (!p->virt) return p->storage + off;
    for (auto mp = p->maps.rbegin(); mp != p->maps.rend(); ++mp) {  // virtual pool: follow the latest mapping that covers va
        const auto phys = g_pools.find(mp->physical);
        if (off >= mp->virt_off && off - mp->virt_off < mp->size && phys != g_pools.end())
            return phys->second.storage + mp->phys_off + (off - mp->virt_off);
    }
    return std::nullopt;
}

bool capture_primary_window_vr_eye(int eye) {
    std::lock_guard<std::mutex> lock(nvn_mutex());
    if (!g_primary_window) return false;
    auto wit = g_windows.find(g_primary_window);
    if (wit == g_windows.end()) return false;
    Window& w = wit->second;
    if (!w.target || !w.target->is_vr_target() || w.textures.empty()) return false;
    const std::uint32_t idx = (w.current_acquired < w.textures.size()) ? w.current_acquired : 0u;
    auto tit = g_textures.find(w.textures[idx]);
    if (tit == g_textures.end() || !tit->second || !tit->second->image) return false;
    Texture& t = *tit->second;

    // Wait for the submitted GPU work of this eye pass to finish before blitting into the XR swapchain
    // and before the second eye pass re-renders into the same window texture.
    wait_for_serial(nullptr, g_submit_serial, UINT64_MAX);

    const std::int32_t tw = static_cast<std::int32_t>(t.desc.width), th = static_cast<std::int32_t>(t.desc.height);
    VkRect2D crop{{0, 0}, {t.desc.width, t.desc.height}};
    if (w.has_crop) {
        const std::int32_t x0 = std::clamp(w.crop[0], 0, tw);
        const std::int32_t x1 = std::clamp(w.crop[0] + w.crop[2], 0, tw);
        const std::int32_t raw_y = g_window_origin_mode == 0 ? (th - (w.crop[1] + w.crop[3])) : w.crop[1];
        const std::int32_t y0 = std::clamp(raw_y, 0, th);
        const std::int32_t y1 = std::clamp(raw_y + w.crop[3], 0, th);
        if (x1 > x0 && y1 > y0)
            crop = {{x0, y0}, {static_cast<std::uint32_t>(x1 - x0), static_cast<std::uint32_t>(y1 - y0)}};
    }
    const auto phys_sr =
        scale_region_2d(crop.offset.x, crop.offset.y, static_cast<std::int32_t>(crop.extent.width),
                        static_cast<std::int32_t>(crop.extent.height), t.desc.width, t.desc.height, t.vk_width,
                        t.vk_height);
    const VkRect2D phys_crop{
        {phys_sr.x0, phys_sr.y0},
        {static_cast<std::uint32_t>(std::max<std::int32_t>(1, phys_sr.x1 - phys_sr.x0)),
         static_cast<std::uint32_t>(std::max<std::int32_t>(1, phys_sr.y1 - phys_sr.y0))}};
    VkImageView src_view = VK_NULL_HANDLE;
    if (t.desc.target == kTarget2D) {
        nvn::TextureViewData unorm_view{};
        const nvn::TextureViewData* pv = nullptr;
        std::uint32_t unorm_fmt = t.desc.format;
        if (t.desc.format == 0x38) unorm_fmt = 0x25;       // RGBA8_SRGB -> RGBA8_UNORM
        else if (t.desc.format == 0x37) unorm_fmt = 0x9D;  // RGBX8_SRGB -> RGBX8_UNORM
        else if (t.desc.format == 0x9B) unorm_fmt = 0x99;  // BGRX8_SRGB -> BGRX8_UNORM
        else if (t.desc.format == 0x9C) unorm_fmt = 0x9A;  // BGRA8_SRGB -> BGRA8_UNORM
        if (unorm_fmt != t.desc.format) {
            unorm_view.mask = 4u;
            unorm_view.format = unorm_fmt;
            pv = &unorm_view;
        }
        const VkFormat vf = vk_format(unorm_fmt);
        if (vf != VK_FORMAT_UNDEFINED && !is_depth_stencil(vf) &&
            blit_supported(vf, VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)) {
            GuestContext dummy_ctx{};
            src_view = ensure_sampled_view(dummy_ctx, t, shader::TexDim::Tex2D, pv);
        }
    }
    ScopedPresentInFlight pguard;
    return w.target->capture_vr_eye(eye, t.image, {t.vk_width, t.vk_height}, phys_crop, t.layout, src_view);
}

void set_vr_hud_capture_mode(bool enabled, int eye) {
    g_vr_hud_capture_eye.store(eye, std::memory_order_relaxed);
    g_vr_hud_capture_enabled.store(enabled, std::memory_order_release);
}

void set_vr_layer_record_kind(std::uint8_t kind) { g_vr_layer_record_kind = kind; }

void set_vr_res_scale_q(std::uint32_t scale_q) {
    g_vr_res_scale_q.store(scale_q == 0u ? 0u : std::clamp(scale_q, 4u, 12u), std::memory_order_relaxed);
}

void set_vr_stereo_ubo_snapshot(bool enabled) {
    g_vr_stereo_ubo_snapshot.store(enabled, std::memory_order_release);
}

void wait_gpu_idle() {
    const auto t0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(nvn_mutex());
    auto& vc = context();
    if (!vc.device || !vc.queue) return;
    {
        std::lock_guard<std::mutex> qlk(vk::queue_mutex());
        vkQueueWaitIdle(vc.queue);
    }
    mark_all_frames_idle(nullptr);
    const auto ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    g_perf.wait_idle_ns.fetch_add(ns, std::memory_order_relaxed);
    g_perf.wait_idle_calls.fetch_add(1u, std::memory_order_relaxed);
}

void record_xr_wait_ns(std::uint64_t ns) {
    g_perf.xr_wait_ns.fetch_add(ns, std::memory_order_relaxed);
    g_perf.xr_wait_calls.fetch_add(1u, std::memory_order_relaxed);
}

void record_stereo_frame_timing(std::uint64_t eye0_ns, std::uint64_t eye1_ns, std::uint64_t stereo_interval_ns) {
    g_perf.stereo_frames.fetch_add(1u, std::memory_order_relaxed);
    g_perf.stereo_eye0_ns.fetch_add(eye0_ns, std::memory_order_relaxed);
    g_perf.stereo_eye1_ns.fetch_add(eye1_ns, std::memory_order_relaxed);
    if (stereo_interval_ns > 0) {
        g_perf.stereo_interval_ns.fetch_add(stereo_interval_ns, std::memory_order_relaxed);
        g_perf.stereo_interval_count.fetch_add(1u, std::memory_order_relaxed);
    }
}
}  // namespace nvn

void register_nvn_core(HleTable& t) {
    t.add("nvnDeviceSetWindowOriginMode", set_window_origin_mode);
    t.add("nvnDeviceSetDepthMode", set_depth_mode);
    t.add("nvnDeviceGetWindowOriginMode", get_window_origin_mode);
    t.add("nvnDeviceGetDepthMode", get_depth_mode);
    {
        std::mutex* saved_ser = t.serialize;
        t.serialize = nullptr;
        t.add("nvnDeviceGetCurrentTimestampInNanoseconds", timestamp_ns);
        t.add("nvnDeviceGetTimestampInNanoseconds", timestamp_ns);
        for (const char* n : {"nvnDeviceSetDebugLabel", "nvnDeviceSetIntermediateShaderCache", "nvnQueueBuilderSetDevice",
                              "nvnQueueBuilderSetDefaults", "nvnQueueBuilderSetFlags", "nvnQueueBuilderSetCommandMemorySize",
                              "nvnQueueBuilderSetComputeMemorySize", "nvnQueueBuilderSetControlMemorySize",
                              "nvnQueueBuilderSetQueueMemory", "nvnQueueBuilderSetCommandFlushThreshold", "nvnQueueFinalize",
                              "nvnQueueFlush", "nvnMemoryPoolBuilderSetDevice", "nvnMemoryPoolSetDebugLabel",
                              "nvnMemoryPoolFlushMappedRange", "nvnMemoryPoolInvalidateMappedRange", "nvnBufferBuilderSetDevice",
                              "nvnTextureBuilderSetDevice", "nvnTextureBuilderSetDepthStencilMode", "nvnWindowBuilderSetDevice",
                              "nvnWindowSetDebugLabel", "nvnSyncSetDebugLabel",
                              "nvnCommandBufferSetDebugLabel", "nvnCommandBufferSetMemoryCallback",
                              "nvnCommandBufferSetMemoryCallbackData"})
            t.add(n, nop);
        t.add("nvnQueueBuilderGetQueueMemorySize", queue_memory_size);
        t.add("nvnQueueInitialize", ret_true);
        t.serialize = saved_ser;
    }
    t.add("nvnQueueSubmitCommands", queue_submit);
    t.add("nvnQueueFinish", queue_finish);

    t.add("nvnMemoryPoolBuilderSetDefaults", pool_builder_defaults);
    t.add("nvnMemoryPoolBuilderSetStorage", pool_builder_storage);
    t.add("nvnMemoryPoolBuilderSetFlags", pool_builder_flags);
    t.add("nvnMemoryPoolInitialize", pool_initialize);
    t.add("nvnMemoryPoolFinalize", pool_finalize);
    t.add("nvnMemoryPoolMap", pool_map);
    t.add("nvnMemoryPoolMapVirtual", pool_map_virtual);
    t.add("nvnMemoryPoolGetBufferAddress", pool_buffer_address);
    t.add("nvnMemoryPoolGetSize", pool_size);
    t.add("nvnMemoryPoolGetFlags", pool_flags);

    t.add("nvnBufferBuilderSetDefaults", buffer_builder_defaults);
    t.add("nvnBufferBuilderSetStorage", buffer_builder_storage);
    t.add("nvnBufferInitialize", buffer_initialize);
    t.add("nvnBufferFinalize", buffer_finalize);
    t.add("nvnBufferMap", buffer_map);
    t.add("nvnBufferGetAddress", buffer_address);
    t.add("nvnBufferGetSize", buffer_size);
    t.add("nvnBufferGetMemoryPool", buffer_pool);
    t.add("nvnBufferGetMemoryOffset", buffer_offset);

    t.add("nvnTextureBuilderSetDefaults", tex_builder_defaults);
    t.add("nvnTextureBuilderSetFlags", tex_builder_flags);
    t.add("nvnTextureBuilderSetTarget", tex_builder_target);
    t.add("nvnTextureBuilderSetFormat", tex_builder_format);
    t.add("nvnTextureBuilderSetLevels", tex_builder_levels);
    t.add("nvnTextureBuilderSetSamples", tex_builder_samples);
    t.add("nvnTextureBuilderSetDepth", tex_builder_depth);
    t.add("nvnTextureBuilderSetSize2D", tex_builder_size2d);
    t.add("nvnTextureBuilderSetWidth", tex_builder_width);
    t.add("nvnTextureBuilderSetHeight", tex_builder_height);
    t.add("nvnTextureBuilderSetSize1D", tex_builder_size1d);
    t.add("nvnTextureBuilderSetSize3D", tex_builder_size3d);
    t.add("nvnTextureBuilderSetPackagedTextureData", tex_builder_packaged);
    t.add("nvnTextureBuilderSetPackagedTextureLayout", tex_builder_packaged_layout);
    t.add("nvnTextureBuilderSetSwizzle", tex_builder_swizzle);
    for (const char* n : {"nvnTextureBuilderSetGLTextureName"})
        t.add(n, nop);
    t.add("nvnTextureBuilderSetStride", tex_builder_stride);
    t.add("nvnTextureBuilderSetStorage", tex_builder_storage);
    t.add("nvnTextureBuilderGetStorageSize", tex_builder_storage_size);
    t.add("nvnTextureBuilderGetStorageAlignment", tex_builder_storage_alignment);
    t.add("nvnTextureInitialize", texture_initialize);

    t.add("nvnWindowBuilderSetDefaults", window_builder_defaults);
    t.add("nvnWindowBuilderSetNativeWindow", window_builder_native);
    t.add("nvnWindowBuilderSetTextures", window_builder_textures);
    t.add("nvnWindowBuilderSetPresentInterval", window_builder_interval);
    t.add("nvnWindowInitialize", window_initialize);
    t.add("nvnWindowSetCrop", window_set_crop);
    t.add("nvnWindowGetCrop", window_get_crop);
    t.add("nvnWindowSetPresentInterval", window_set_interval);
    t.add("nvnWindowGetPresentInterval", window_get_interval);
    t.add("nvnWindowAcquireTexture", window_acquire_texture);
    t.add("nvnQueueAcquireTexture", queue_acquire_texture);
    t.add("nvnQueuePresentTexture", queue_present_texture);

    t.add("nvnSyncInitialize", sync_initialize);
    t.add("nvnSyncFinalize", sync_finalize);
    t.add("nvnQueueFenceSync", queue_fence_sync);
    t.add("nvnSyncWait", sync_wait);
    t.add("nvnQueueWaitSync", ret_true);

    for (const char* kind : {"Sampler", "Texture"}) {
        const std::string p = std::string("nvn") + kind + "Pool";
        t.add(p + "Initialize", descriptor_pool_initialize);
        t.add(p + "Finalize", descriptor_pool_finalize);
        t.add(p + "GetMemoryPool", descriptor_pool_memory_pool);
        t.add(p + "GetMemoryOffset", descriptor_pool_offset);
        t.add(p + "GetSize", descriptor_pool_size);
        t.add(p + "SetDebugLabel", nop);
    }

    t.add("nvnSamplerBuilderSetDevice", nop);
    t.add("nvnSamplerBuilderSetDefaults", sampler_builder_defaults);
    t.add("nvnSamplerBuilderSetMinMagFilter", sampler_set_filter);
    t.add("nvnSamplerBuilderSetWrapMode", sampler_set_wrap);
    t.add("nvnSamplerBuilderSetLodClamp", sampler_set_lod_clamp);
    t.add("nvnSamplerBuilderSetLodBias", sampler_set_lod_bias);
    t.add("nvnSamplerBuilderSetCompare", sampler_set_compare);
    t.add("nvnSamplerBuilderSetBorderColor", sampler_set_border_f);
    t.add("nvnSamplerBuilderSetBorderColori", sampler_set_border_i);
    t.add("nvnSamplerBuilderSetBorderColorui", sampler_set_border_i);
    t.add("nvnSamplerBuilderSetMaxAnisotropy", sampler_set_aniso);
    t.add("nvnSamplerBuilderSetReductionFilter", sampler_set_reduction);
    t.add("nvnSamplerBuilderSetLodSnap", sampler_set_lod_snap);
    t.add("nvnSamplerInitialize", sampler_initialize);
    t.add("nvnSamplerFinalize", sampler_finalize);
    t.add("nvnSamplerSetDebugLabel", nop);
    t.add("nvnSamplerPoolRegisterSampler", register_sampler);
    t.add("nvnSamplerPoolRegisterSamplerBuilder", register_sampler_builder);

    t.add("nvnTexturePoolRegisterTexture", texpool_register);
    t.add("nvnTexturePoolRegisterImage", texpool_register);
    for (const auto& p : nvn_procs()) {  // every other sampler / sampler-builder query
        const std::string n = p.name;
        if (n.rfind("nvnSampler", 0) == 0 && n.rfind("nvnSamplerPool", 0) != 0 && !t.implemented(t.find(n))) t.add_named(n, sampler_query);
    }
    t.add("nvnCommandBufferInitialize", cmdbuf_initialize);
    t.add("nvnCommandBufferFinalize", cmdbuf_finalize);
    t.add("nvnCommandBufferAddCommandMemory", cmdbuf_add_command_memory);
    t.add("nvnCommandBufferAddControlMemory", cmdbuf_add_control_memory);
    t.add("nvnCommandBufferGetCommandMemorySize", cmdbuf_command_size);
    t.add("nvnCommandBufferGetControlMemorySize", cmdbuf_control_size);
    t.add("nvnCommandBufferGetCommandMemoryUsed", cmdbuf_command_used);
    t.add("nvnCommandBufferGetControlMemoryUsed", cmdbuf_control_used);
    t.add("nvnCommandBufferGetCommandMemoryFree", cmdbuf_command_free);
    t.add("nvnCommandBufferGetControlMemoryFree", cmdbuf_control_free);
    t.add("nvnCommandBufferBeginRecording", cmdbuf_begin);
    t.add("nvnCommandBufferEndRecording", cmdbuf_end);
    t.add("nvnDeviceFinalizeCommandHandle", device_finalize_command_handle);
    // Everything else the game records into a command buffer is kept as a host-side command.
    for (const auto& p : nvn_procs()) {
        const std::string n = p.name;
        if (n.rfind("nvnCommandBuffer", 0) == 0 && !t.implemented(t.find(n))) {
            cmd_meta_of(n);
            t.add_named(n, cmdbuf_record);
        }
    }
    // Texture / texture-builder queries and the texel transfer calls: answered from the host state.
    for (const auto& p : nvn_procs()) {
        const std::string n = p.name;
        const bool texture = n.rfind("nvnTexture", 0) == 0 && n.rfind("nvnTexturePool", 0) != 0 && n.rfind("nvnTextureView", 0) != 0;
        if (texture && !t.implemented(t.find(n))) t.add_named(n, texture_query);
    }
}

}  // namespace armsvr

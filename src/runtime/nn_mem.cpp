// nn::mem::StandardAllocator (a real free-list allocator) and nn::lmem frame heaps (bump), over memory the game
// hands in (already committed guest heap blocks). State lives on the host, keyed by the guest object / heap
// address; the game's memory holds only the allocations themselves.
#include <algorithm>
#include <map>
#include <mutex>
#include <set>
#include <unordered_map>

#include "runtime/hle.h"

namespace armsvr {
namespace {

// Free blocks by address (coalesced on free) + (size, address) index for O(log F) best-fit allocation.
struct Heap {
    std::map<GuestAddr, std::uint64_t> free_blocks;
    std::set<std::pair<std::uint64_t, GuestAddr>> by_size;
    std::unordered_map<GuestAddr, std::uint64_t> used;
    std::uint64_t free_total = 0;

    void add_free(GuestAddr a, std::uint64_t n) {
        free_blocks[a] = n;
        by_size.emplace(n, a);
    }
    void init(GuestAddr begin, std::uint64_t size) {
        free_blocks.clear();
        by_size.clear();
        used.clear();
        if (size) add_free(begin, size);
        free_total = size;
    }
    GuestAddr allocate(std::uint64_t size, std::uint64_t align) {
        if (align < 16) align = 16;
        if (align & (align - 1)) return 0;
        size = (std::max<std::uint64_t>(size, 1) + 15) & ~15ull;
        auto best = by_size.end();
        GuestAddr best_p = 0;
        for (auto it = by_size.lower_bound({size, 0}); it != by_size.end(); ++it) {
            const auto [n, a] = *it;
            const GuestAddr p = (a + align - 1) & ~(align - 1);
            if (p >= a && p - a <= n - size) {
                best = it;
                best_p = p;
                break;
            }
        }
        if (best == by_size.end()) return 0;
        const auto [n, a] = *best;
        by_size.erase(best);
        free_blocks.erase(a);
        const GuestAddr end = a + n;
        if (best_p > a) add_free(a, best_p - a);                    // alignment padding stays free
        if (best_p + size < end) add_free(best_p + size, end - (best_p + size));
        used[best_p] = size;
        free_total -= size;
        return best_p;
    }
    void release(GuestAddr p) {
        const auto u = used.find(p);
        if (u == used.end()) return;  // null, foreign or already freed
        GuestAddr a = p;
        std::uint64_t n = u->second;
        used.erase(u);
        free_total += n;
        auto next = free_blocks.lower_bound(a);
        if (next != free_blocks.end() && a + n == next->first) {  // merge with the following block
            by_size.erase({next->second, next->first});
            n += next->second;
            next = free_blocks.erase(next);
        }
        if (next != free_blocks.begin()) {
            const auto prev = std::prev(next);
            if (prev->first + prev->second == a) {  // merge with the preceding block
                by_size.erase({prev->second, prev->first});
                a = prev->first;
                n += prev->second;
                free_blocks.erase(prev);
            }
        }
        add_free(a, n);
    }
    std::uint64_t size_of(GuestAddr p) const {
        const auto u = used.find(p);
        return u == used.end() ? 0 : u->second;
    }
};
struct Frame { GuestAddr begin = 0, end = 0, next = 0; };

std::unordered_map<GuestAddr, Heap> g_heaps;    // StandardAllocator object -> heap
std::unordered_map<GuestAddr, Frame> g_frames;  // lmem heap handle -> frame heap

void std_ctor(GuestContext& c, GuestMemory&) { g_heaps[c.x[0]] = {}; }  // StandardAllocator()
void std_init(GuestContext& c, GuestMemory& m) {  // Initialize(void* addr, size_t size) / StandardAllocator(addr, size)
    if (!m.contains(c.x[1], c.x[2])) {
        log("StandardAllocator: region 0x%llx+0x%llx outside guest memory", static_cast<unsigned long long>(c.x[1]),
            static_cast<unsigned long long>(c.x[2]));
        return;
    }
    g_heaps[c.x[0]].init(c.x[1], c.x[2]);
}
void note_failure(GuestAddr heap, std::uint64_t size, std::uint64_t align) {
    log("StandardAllocator 0x%llx: cannot allocate %llu bytes (align %llu), %llu free in %zu blocks", static_cast<unsigned long long>(heap),
        static_cast<unsigned long long>(size), static_cast<unsigned long long>(align), static_cast<unsigned long long>(g_heaps[heap].free_total),
        g_heaps[heap].free_blocks.size());
}
void std_allocate(GuestContext& c, GuestMemory&) {  // (size)
    const GuestAddr h = c.x[0];
    c.x[0] = g_heaps[h].allocate(c.x[1], 16);
    if (!c.x[0]) note_failure(h, c.x[1], 16);
}
void std_allocate_aligned(GuestContext& c, GuestMemory&) {  // (size, align)
    const GuestAddr h = c.x[0];
    c.x[0] = g_heaps[h].allocate(c.x[1], c.x[2]);
    if (!c.x[0]) note_failure(h, c.x[1], c.x[2]);
}
void std_free(GuestContext& c, GuestMemory&) { g_heaps[c.x[0]].release(c.x[1]); }  // (void* p)
void std_reallocate(GuestContext& c, GuestMemory& m) {  // (void* p, size_t size)
    Heap& h = g_heaps[c.x[0]];
    const GuestAddr old = c.x[1];
    const std::uint64_t size = c.x[2];
    if (!old) return void(c.x[0] = h.allocate(size, 16));
    if (!size) return h.release(old), void(c.x[0] = 0);
    const std::uint64_t old_size = h.size_of(old);
    if (size <= old_size) return void(c.x[0] = old);  // shrinking keeps the block
    const GuestAddr p = h.allocate(size, 16);
    if (p) {
        std::memcpy(m.host(p), m.host(old), old_size);
        h.release(old);
    }
    c.x[0] = p;  // 0 leaves the old block valid, as the SDK does
}
void std_free_size(GuestContext& c, GuestMemory&) { c.x[0] = g_heaps[c.x[0]].free_total; }  // GetTotalFreeSize() const
void nop(GuestContext&, GuestMemory&) {}

// nn::lmem: HeapHandle CreateFrameHeap(void* addr, size_t size, int option); the handle is the address.
void frame_create(GuestContext& c, GuestMemory& m) {
    if (!m.contains(c.x[0], c.x[1])) {
        c.x[0] = 0;
        return;
    }
    g_frames[c.x[0]] = {c.x[0], c.x[0] + c.x[1], c.x[0]};
}
void frame_allocate(GuestContext& c, GuestMemory&) {  // (HeapHandle, size_t size, int alignment); negative = from the tail
    Frame& f = g_frames[c.x[0]];
    const std::int32_t a = static_cast<std::int32_t>(c.x[2]);
    const std::uint64_t align = std::max<std::uint64_t>(16, a < 0 ? -a : a), size = c.x[1];
    const GuestAddr p = (f.next + align - 1) & ~(align - 1);
    if (p < f.next || size > f.end - std::min(p, f.end)) return void(c.x[0] = 0);
    f.next = p + size;
    c.x[0] = p;
}

}  // namespace

void register_nn_mem(HleTable& t) {
    static std::mutex lock;  // host state shared by all guest threads
    t.serialize = &lock;
    t.add("_ZN2nn3mem17StandardAllocatorC1Ev", std_ctor);
    t.add("_ZN2nn3mem17StandardAllocatorC1EPvm", std_init);
    t.add("_ZN2nn3mem17StandardAllocator10InitializeEPvm", std_init);
    t.add("_ZN2nn3mem17StandardAllocator8AllocateEm", std_allocate);
    t.add("_ZN2nn3mem17StandardAllocator8AllocateEmm", std_allocate_aligned);
    t.add("_ZN2nn3mem17StandardAllocator10ReallocateEPvm", std_reallocate);
    t.add("_ZN2nn3mem17StandardAllocator4FreeEPv", std_free);
    t.add("_ZN2nn3mem17StandardAllocator8FinalizeEv", nop);
    t.add("_ZNK2nn3mem17StandardAllocator16GetTotalFreeSizeEv", std_free_size);
    t.add("_ZN2nn4lmem15CreateFrameHeapEPvmi", frame_create);
    t.add("_ZN2nn4lmem21AllocateFromFrameHeapEPNS0_6detail8HeapHeadEmi", frame_allocate);
    t.add("_ZN2nn4lmem16DestroyFrameHeapEPNS0_6detail8HeapHeadE", nop);
    t.serialize = nullptr;
}

}  // namespace armsvr

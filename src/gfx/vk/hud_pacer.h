#pragma once
// Pure C++ frame-time tracker, 60 Hz frame pacer math, and lightweight 5x7 bitmap HUD rasterizer
// for the top-left FPS / frametime overlay. Kept free of Vulkan/Win32 headers for direct unit testing.
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace armsvr::vk {

// Sliding-window average FPS and frametime tracker (last 64 frames).
class FpsTracker {
public:
    static constexpr std::size_t kWindow = 64;

    void reset() {
        deltas_.fill(0);
        head_ = 0;
        count_ = 0;
        sum_ns_ = 0;
        last_ns_ = 0;
        has_last_ = false;
    }

    void record(std::int64_t now_ns) {
        if (!has_last_) {
            last_ns_ = now_ns;
            has_last_ = true;
            return;
        }
        const std::int64_t dt = now_ns - last_ns_;
        last_ns_ = now_ns;
        if (dt <= 0) return;
        if (dt > 2'000'000'000LL) {
            // Window was dragged/minimized or paused: restart smoothing window cleanly.
            deltas_.fill(0);
            head_ = 0;
            count_ = 0;
            sum_ns_ = 0;
            return;
        }
        if (count_ == kWindow) {
            sum_ns_ -= deltas_[head_];
        } else {
            ++count_;
        }
        deltas_[head_] = dt;
        sum_ns_ += dt;
        head_ = (head_ + 1) % kWindow;
    }

    std::size_t sample_count() const { return count_; }

    double avg_frame_ms() const {
        if (count_ == 0 || sum_ns_ <= 0) return 0.0;
        return (static_cast<double>(sum_ns_) / static_cast<double>(count_)) / 1e6;
    }

    double avg_fps() const {
        const double ms = avg_frame_ms();
        return ms > 1e-4 ? 1000.0 / ms : 0.0;
    }

    double min_frame_ms() const {
        if (count_ == 0) return 0.0;
        std::int64_t best = deltas_[0];
        for (std::size_t i = 1; i < count_; ++i) best = std::min(best, deltas_[i]);
        return static_cast<double>(best) / 1e6;
    }

    double max_frame_ms() const {
        if (count_ == 0) return 0.0;
        std::int64_t worst = deltas_[0];
        for (std::size_t i = 1; i < count_; ++i) worst = std::max(worst, deltas_[i]);
        return static_cast<double>(worst) / 1e6;
    }

private:
    std::array<std::int64_t, kWindow> deltas_{};
    std::size_t head_ = 0;
    std::size_t count_ = 0;
    std::int64_t sum_ns_ = 0;
    std::int64_t last_ns_ = 0;
    bool has_last_ = false;
};

// Drift-free deadline pacer with anti-burst hitch resync.
// Usage per frame:
//   const std::int64_t deadline = pacer.begin_wait(now_ns, period_ns);
//   if (deadline > now_ns) sleep_until(deadline);
//   pacer.end_wait(steady_now_ns(), period_ns);   // the time the wait ended (before the present call)
// No frame interval can be shorter than period - max_catchup(period): a late frame never causes a burst above the cap.
class FramePacer {
public:
    // Largest amount a frame may run early to recover a small lateness (0.5 ms, or period/16 at very high rates).
    static constexpr std::int64_t max_catchup(std::int64_t period_ns) {
        return period_ns / 16 < 500'000LL ? period_ns / 16 : 500'000LL;
    }
    // Lateness beyond which the schedule is re-anchored on the current frame instead of catching up.
    static constexpr std::int64_t resync_threshold(std::int64_t period_ns) {
        return period_ns / 4 < 2'000'000LL ? period_ns / 4 : 2'000'000LL;
    }

    void reset() {
        active_ = false;
        next_deadline_ns_ = 0;
        last_period_ns_ = 0;
    }

    // Re-anchors the next deadline directly from now_ns (used after a large post-wait present stall).
    void reanchor(std::int64_t now_ns, std::int64_t target_period_ns) {
        if (target_period_ns <= 0) {
            reset();
            return;
        }
        active_ = true;
        last_period_ns_ = target_period_ns;
        next_deadline_ns_ = now_ns + target_period_ns;
    }

    // Returns the target steady_clock deadline in ns if the caller should wait, or 0 if no wait is needed.
    std::int64_t begin_wait(std::int64_t now_ns, std::int64_t target_period_ns) const {
        if (target_period_ns <= 0 || !active_ || last_period_ns_ != target_period_ns) return 0;
        const std::int64_t rem = next_deadline_ns_ - now_ns;
        if (rem <= 0) return 0;
        return now_ns + std::min(rem, target_period_ns * 2);
    }

    // Advances the next deadline once the wait for this frame is over.
    void end_wait(std::int64_t now_ns, std::int64_t target_period_ns) {
        if (target_period_ns <= 0) {
            reset();
            return;
        }
        if (!active_ || last_period_ns_ != target_period_ns) {
            active_ = true;
            last_period_ns_ = target_period_ns;
            next_deadline_ns_ = now_ns + target_period_ns;
            return;
        }
        const std::int64_t lateness = now_ns - next_deadline_ns_;
        if (lateness > resync_threshold(target_period_ns)) {
            // Loading/shader stall: re-anchor instead of fast-forwarding through the backlog.
            next_deadline_ns_ = now_ns + target_period_ns;
        } else {
            next_deadline_ns_ += target_period_ns;
            const std::int64_t min_next = now_ns + target_period_ns - max_catchup(target_period_ns);
            if (next_deadline_ns_ < min_next) next_deadline_ns_ = min_next;
        }
    }

    std::int64_t next_deadline_ns() const { return next_deadline_ns_; }

private:
    bool active_ = false;
    std::int64_t next_deadline_ns_ = 0;
    std::int64_t last_period_ns_ = 0;
};

// Fixed 60 Hz simulation gate for decoupling >60 FPS presentation from ARMS's fixed 1/60 s procCalc_ step.
// Uses exact rational accumulation (dt_ns * 60 vs 1e9) so gameplay stays at 1.000x speed at any FPS.
class SimStepGate {
public:
    static constexpr std::int64_t kHz = 60;
    static constexpr std::int64_t kDenom = 1'000'000'000LL;
    static constexpr std::int64_t kHitchClampNs = 50'000'000LL;  // >50 ms stall: advance 1 step without fast-forward

    void reset() {
        initialized_ = false;
        last_ns_ = 0;
        accum_ = 0;
    }

    bool should_step(std::int64_t now_ns) {
        if (!initialized_) {
            initialized_ = true;
            last_ns_ = now_ns;
            accum_ = 0;
            return true;
        }
        const std::int64_t dt_ns = now_ns - last_ns_;
        last_ns_ = now_ns;
        if (dt_ns <= 0) return false;
        if (dt_ns > kHitchClampNs) {
            accum_ = 0;
            return true;
        }
        accum_ += dt_ns * kHz;
        if (accum_ >= kDenom) {
            accum_ -= kDenom;
            if (accum_ > kDenom) accum_ = kDenom;
            return true;
        }
        return false;
    }

private:
    bool initialized_ = false;
    std::int64_t last_ns_ = 0;
    std::int64_t accum_ = 0;
};

// Lightweight CPU-rasterized top-left FPS/frametime HUD pill (5x7 pixel font at 2x scale).
struct HudBitmap {
    static constexpr std::uint32_t kWidth = 280;
    static constexpr std::uint32_t kHeight = 28;
    static constexpr std::int32_t kMarginX = 12;
    static constexpr std::int32_t kMarginY = 12;
    static constexpr std::size_t kByteSize = std::size_t(kWidth) * kHeight * 4;

    static const std::uint8_t* glyph5x7(char ch) {
        static constexpr std::uint8_t kBlank[7] = {0, 0, 0, 0, 0, 0, 0};
        static constexpr std::uint8_t kDigits[10][7] = {
            {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E},  // 0
            {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E},  // 1
            {0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F},  // 2
            {0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E},  // 3
            {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02},  // 4
            {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E},  // 5
            {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E},  // 6
            {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08},  // 7
            {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E},  // 8
            {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C},  // 9
        };
        static constexpr std::uint8_t kF[7] = {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10};
        static constexpr std::uint8_t kP[7] = {0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10};
        static constexpr std::uint8_t kS[7] = {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E};
        static constexpr std::uint8_t kM[7] = {0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11};
        static constexpr std::uint8_t kLowerM[7] = {0x00, 0x00, 0x1A, 0x15, 0x15, 0x15, 0x15};
        static constexpr std::uint8_t kLowerS[7] = {0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E};
        static constexpr std::uint8_t kDot[7] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C};
        static constexpr std::uint8_t kColon[7] = {0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00};
        static constexpr std::uint8_t kPipe[7] = {0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04};
        static constexpr std::uint8_t kDash[7] = {0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00};
        static constexpr std::uint8_t kSlash[7] = {0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10};
        static constexpr std::uint8_t kH[7] = {0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11};
        static constexpr std::uint8_t kZ[7] = {0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F};
        static constexpr std::uint8_t kLowerZ[7] = {0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F};

        if (ch >= '0' && ch <= '9') return kDigits[ch - '0'];
        switch (ch) {
            case 'F': case 'f': return kF;
            case 'P': case 'p': return kP;
            case 'S': return kS;
            case 's': return kLowerS;
            case 'M': return kM;
            case 'm': return kLowerM;
            case 'H': case 'h': return kH;
            case 'Z': return kZ;
            case 'z': return kLowerZ;
            case '.': return kDot;
            case ':': return kColon;
            case '|': return kPipe;
            case '-': return kDash;
            case '/': return kSlash;
            default: return kBlank;
        }
    }

    static void put_px(std::uint8_t* dst, std::uint32_t x, std::uint32_t y, std::uint8_t r, std::uint8_t g,
                       std::uint8_t b, std::uint8_t a, bool bgra) {
        if (x >= kWidth || y >= kHeight) return;
        std::uint8_t* p = dst + (std::size_t(y) * kWidth + x) * 4;
        if (bgra) {
            p[0] = b;
            p[1] = g;
            p[2] = r;
            p[3] = a;
        } else {
            p[0] = r;
            p[1] = g;
            p[2] = b;
            p[3] = a;
        }
    }

    static void render(std::uint8_t* dst, std::string_view text, double fps, bool bgra) {
        if (!dst) return;
        for (std::uint32_t y = 0; y < kHeight; ++y) {
            for (std::uint32_t x = 0; x < kWidth; ++x) {
                const bool border = (x == 0 || y == 0 || x + 1 == kWidth || y + 1 == kHeight);
                if (border) put_px(dst, x, y, 72, 94, 122, 255, bgra);
                else put_px(dst, x, y, 16, 20, 26, 255, bgra);
            }
        }
        std::uint8_t tr = 120, tg = 255, tb = 165;  // green >= 55 FPS
        if (fps > 0.1 && fps < 35.0) tr = 255, tg = 115, tb = 115;
        else if (fps > 0.1 && fps < 55.0) tr = 255, tg = 220, tb = 95;

        constexpr std::uint32_t kScale = 2;
        constexpr std::uint32_t kCharAdv = 6 * kScale;
        const std::uint32_t start_x = 10;
        const std::uint32_t start_y = (kHeight - 7 * kScale) / 2;
        std::uint32_t cx = start_x;
        for (char ch : text) {
            if (cx + 5 * kScale + 4 > kWidth) break;
            const std::uint8_t* g = glyph5x7(ch);
            for (std::uint32_t row = 0; row < 7; ++row) {
                const std::uint8_t bits = g[row];
                for (std::uint32_t col = 0; col < 5; ++col) {
                    if ((bits >> (4 - col)) & 1u) {
                        for (std::uint32_t sy = 0; sy < kScale; ++sy)
                            for (std::uint32_t sx = 0; sx < kScale; ++sx)
                                put_px(dst, cx + col * kScale + sx, start_y + row * kScale + sy, tr, tg, tb, 255, bgra);
                    }
                }
            }
            cx += kCharAdv;
        }
    }
};

}  // namespace armsvr::vk

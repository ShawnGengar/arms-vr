#pragma once
// Internal audio DSP helpers and test hooks for nn::audio (pure C++: ADPCM decode, Q14 biquad filter,
// bounded-latency stereo ring buffer, and test controls so unit tests run without opening a hardware device).
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace armsvr::audio {

constexpr std::uint32_t kOutputSampleRate = 48000;
constexpr std::uint32_t kOutputChannels = 2;
constexpr std::uint32_t kTickFrames = 240;  // 5 ms at 48 kHz

struct AdpcmState {
    std::int16_t yn1 = 0;
    std::int16_t yn2 = 0;
};

std::int16_t decode_adpcm_nibble(std::uint8_t header, std::int32_t nibble_signed, const std::int16_t coeffs[16],
                                 AdpcmState& st);
void decode_adpcm_frame(const std::uint8_t frame[8], const std::int16_t coeffs[16], AdpcmState& st,
                        std::int16_t out[14]);

struct BiquadFilter {
    bool enabled = false;
    float b0 = 1.f, b1 = 0.f, b2 = 0.f;
    float a0 = 0.f, a1 = 0.f;
    float x1 = 0.f, x2 = 0.f;
    float y1 = 0.f, y2 = 0.f;

    void reset_state();
    float process(float x);
};

class StereoRingBuffer {
public:
    static constexpr std::size_t kCapacityFrames = 4800;    // 100 ms at 48 kHz
    static constexpr std::size_t kHighWaterFrames = 3600;   // 75 ms triggers trim
    static constexpr std::size_t kTrimTargetFrames = 1440;  // 30 ms retained after trim

    StereoRingBuffer();

    void push(const float* interleaved_lr, std::size_t frames);
    std::size_t pop(float* out_lr, std::size_t max_frames);
    std::size_t available() const;
    void clear();

private:
    mutable std::mutex mu_;
    std::vector<float> buf_;
    std::size_t head_ = 0;
    std::size_t tail_ = 0;
    std::size_t count_ = 0;
    float last_l_ = 0.f;
    float last_r_ = 0.f;
};

// Host WASAPI output device enumeration and live hot-swap selection.
struct AudioOutputDevice {
    std::string id;    // WASAPI endpoint ID
    std::string name;  // Friendly UTF-8 display name
    bool is_default = false;
};

std::vector<AudioOutputDevice> enumerate_output_devices();
void set_preferred_output_device(const std::string& device_id);  // empty = Windows default (eMultimedia)
std::string preferred_output_device();
std::string active_output_device_name();

// Test controls (do not affect normal game execution).
void set_wasapi_enabled(bool enabled);
std::size_t pop_output_for_test(float* out_lr, std::size_t max_frames);
void reset_audio_state_for_test();

}  // namespace armsvr::audio

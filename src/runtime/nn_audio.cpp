// nn::audio: Nintendo Switch AudioRenderer + AudioOut HLE backed by a real Win32 WASAPI output stream.
// Voices (PCM8/PCM16/PCM24/PCM32/PCMFloat + GC/DSP-ADPCM) decode WaveBuffers with pitch/sample-rate
// resampling and Q14 biquad filtering into SubMix -> FinalMix -> DeviceSink / CircularBufferSink, pushing
// interleaved 48 kHz stereo float audio into a lock-guarded ring buffer drained by an event-driven WASAPI thread.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <mmreg.h>
#include <audioclient.h>
#include <mmdeviceapi.h>
#include <objbase.h>
#include <propsys.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "runtime/hle.h"
#include "runtime/host_settings.h"
#include "runtime/nn_audio.h"
#include "runtime/nn_os_sync.h"

namespace armsvr {
namespace audio {

namespace {

std::atomic<bool> g_wasapi_enabled{true};

constexpr std::int16_t clamp_s16(std::int32_t v) {
    return static_cast<std::int16_t>(std::clamp<std::int32_t>(v, -32768, 32767));
}

}  // namespace

std::int16_t decode_adpcm_nibble(std::uint8_t header, std::int32_t nibble_signed, const std::int16_t coeffs[16],
                                 AdpcmState& st) {
    const int shift = header & 0x0F;
    const int pred = (header >> 4) & 0x07;
    const std::int32_t scale = 1 << shift;
    const std::int32_t c0 = coeffs[pred * 2];
    const std::int32_t c1 = coeffs[pred * 2 + 1];
    const std::int32_t predicted =
        ((nibble_signed * scale) << 11) + 1024 + c0 * static_cast<std::int32_t>(st.yn1) +
        c1 * static_cast<std::int32_t>(st.yn2);
    const std::int16_t s = clamp_s16(predicted >> 11);
    st.yn2 = st.yn1;
    st.yn1 = s;
    return s;
}

void decode_adpcm_frame(const std::uint8_t frame[8], const std::int16_t coeffs[16], AdpcmState& st,
                        std::int16_t out[14]) {
    const std::uint8_t hdr = frame[0];
    for (int i = 0; i < 7; ++i) {
        const std::uint8_t b = frame[1 + i];
        int hi = (b >> 4) & 0x0F;
        int lo = b & 0x0F;
        if (hi >= 8) hi -= 16;
        if (lo >= 8) lo -= 16;
        out[i * 2] = decode_adpcm_nibble(hdr, hi, coeffs, st);
        out[i * 2 + 1] = decode_adpcm_nibble(hdr, lo, coeffs, st);
    }
}

void BiquadFilter::reset_state() { x1 = x2 = y1 = y2 = 0.f; }

float BiquadFilter::process(float x) {
    if (!enabled) return x;
    const float y = b0 * x + b1 * x1 + b2 * x2 + a0 * y1 + a1 * y2;
    if (!std::isfinite(y) || std::fabs(y) > 1e4f) {
        reset_state();
        return x;
    }
    x2 = x1;
    x1 = x;
    y2 = y1;
    y1 = y;
    return y;
}

StereoRingBuffer::StereoRingBuffer() : buf_(kCapacityFrames * 2, 0.f) {}

void StereoRingBuffer::push(const float* interleaved_lr, std::size_t frames) {
    if (!interleaved_lr || frames == 0) return;
    std::lock_guard<std::mutex> g(mu_);
    if (frames >= kCapacityFrames) {
        const float* tail = interleaved_lr + (frames - kTrimTargetFrames) * 2;
        head_ = 0;
        tail_ = 0;
        count_ = 0;
        for (std::size_t i = 0; i < kTrimTargetFrames; ++i) {
            buf_[head_ * 2] = tail[i * 2];
            buf_[head_ * 2 + 1] = tail[i * 2 + 1];
            head_ = (head_ + 1) % kCapacityFrames;
            ++count_;
        }
        return;
    }
    if (count_ + frames > kCapacityFrames) {
        const std::size_t drop = (count_ + frames) - kCapacityFrames;
        tail_ = (tail_ + drop) % kCapacityFrames;
        count_ -= drop;
    }
    for (std::size_t i = 0; i < frames; ++i) {
        buf_[head_ * 2] = interleaved_lr[i * 2];
        buf_[head_ * 2 + 1] = interleaved_lr[i * 2 + 1];
        head_ = (head_ + 1) % kCapacityFrames;
    }
    count_ += frames;
    if (count_ > kHighWaterFrames) {
        const std::size_t drop = count_ - kTrimTargetFrames;
        tail_ = (tail_ + drop) % kCapacityFrames;
        count_ -= drop;
    }
}

std::size_t StereoRingBuffer::pop(float* out_lr, std::size_t max_frames) {
    if (!out_lr || max_frames == 0) return 0;
    std::lock_guard<std::mutex> g(mu_);
    const std::size_t got = std::min(max_frames, count_);
    for (std::size_t i = 0; i < got; ++i) {
        out_lr[i * 2] = buf_[tail_ * 2];
        out_lr[i * 2 + 1] = buf_[tail_ * 2 + 1];
        tail_ = (tail_ + 1) % kCapacityFrames;
    }
    count_ -= got;
    if (got > 0) {
        last_l_ = out_lr[(got - 1) * 2];
        last_r_ = out_lr[(got - 1) * 2 + 1];
    }
    if (got < max_frames) {
        std::size_t fill_at = got;
        if (last_l_ != 0.f || last_r_ != 0.f) {
            const std::size_t fade = std::min<std::size_t>(16, max_frames - got);
            for (std::size_t k = 0; k < fade; ++k) {
                const float gain = static_cast<float>(fade - 1 - k) / static_cast<float>(fade);
                out_lr[(fill_at + k) * 2] = last_l_ * gain;
                out_lr[(fill_at + k) * 2 + 1] = last_r_ * gain;
            }
            fill_at += fade;
            last_l_ = 0.f;
            last_r_ = 0.f;
        }
        if (fill_at < max_frames)
            std::memset(out_lr + fill_at * 2, 0, (max_frames - fill_at) * 2 * sizeof(float));
    }
    return got;
}

std::size_t StereoRingBuffer::available() const {
    std::lock_guard<std::mutex> g(mu_);
    return count_;
}

void StereoRingBuffer::clear() {
    std::lock_guard<std::mutex> g(mu_);
    head_ = tail_ = count_ = 0;
    last_l_ = last_r_ = 0.f;
}

}  // namespace audio

namespace {

constexpr std::int64_t kUpdatePeriodNs = 5'000'000;
// nn::audio::MemoryPoolType::State (Switch SDK):
// Invalid = 0, Attached = 1 (confirmed in shard_055.cpp), RequestAttach = 2, Detached = 3, RequestDetach = 4.
constexpr std::int32_t kPoolAttached = 1, kPoolDetached = 3;
constexpr std::int32_t kVoiceStarted = 0, kVoiceStopped = 1;  // Started 0, Stopped 1, Paused 2

constexpr GUID kClsidMMDeviceEnumerator = {0xbcde0395, 0xe52f, 0x467c, {0x8e, 0x3d, 0xc4, 0x57, 0x92, 0x91, 0x69, 0x2e}};
constexpr GUID kIidIMMDeviceEnumerator = {0xa95664d2, 0x9614, 0x4f35, {0xa7, 0x46, 0xde, 0x8d, 0xb6, 0x36, 0x17, 0xe6}};
constexpr GUID kIidIMMNotificationClient = {0x7991eec9, 0x7e89, 0x4d85, {0x83, 0x90, 0x6c, 0x70, 0x3c, 0xec, 0x60, 0xc0}};
constexpr GUID kIidIUnknown = {0x00000000, 0x0000, 0x0000, {0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46}};
constexpr GUID kIidIAudioClient = {0x1cb9ad4c, 0xdbfa, 0x4c32, {0xb1, 0x78, 0xc2, 0xf5, 0x68, 0xa7, 0x03, 0xb2}};
constexpr GUID kIidIAudioRenderClient = {0xf294acfc, 0x3146, 0x4483, {0xa7, 0xbf, 0xad, 0xdc, 0xa7, 0xc2, 0x60, 0xe2}};
constexpr GUID kSubtypeIeeeFloat = {0x00000003, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71}};
constexpr GUID kSubtypePcm = {0x00000001, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71}};
constexpr PROPERTYKEY kPkeyDeviceFriendlyName = {
    {0xa45c254e, 0xdf1c, 0x4efd, {0x80, 0x20, 0x67, 0xd1, 0x46, 0xa8, 0x50, 0xe0}}, 14};

template <class T>
struct ComPtr {
    T* p = nullptr;
    ComPtr() = default;
    ~ComPtr() { reset(); }
    ComPtr(const ComPtr&) = delete;
    ComPtr& operator=(const ComPtr&) = delete;
    void reset(T* np = nullptr) {
        if (p) p->Release();
        p = np;
    }
    T* get() const { return p; }
    T* operator->() const { return p; }
    explicit operator bool() const { return p != nullptr; }
};

std::string wide_to_utf8(LPCWSTR ws) {
    if (!ws || !*ws) return {};
    const int need = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
    if (need <= 1) return {};
    std::string out(static_cast<std::size_t>(need - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, -1, out.data(), need, nullptr, nullptr);
    return out;
}

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int need = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (need <= 1) return {};
    std::wstring out(static_cast<std::size_t>(need - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), need);
    return out;
}

std::string query_device_id(IMMDevice* dev) {
    if (!dev) return {};
    LPWSTR raw = nullptr;
    if (FAILED(dev->GetId(&raw)) || !raw) return {};
    std::string id = wide_to_utf8(raw);
    CoTaskMemFree(raw);
    return id;
}

std::string query_device_friendly_name(IMMDevice* dev) {
    if (!dev) return {};
    ComPtr<IPropertyStore> store;
    if (SUCCEEDED(dev->OpenPropertyStore(STGM_READ, &store.p)) && store) {
        PROPVARIANT pv;
        PropVariantInit(&pv);
        if (SUCCEEDED(store->GetValue(kPkeyDeviceFriendlyName, &pv))) {
            std::string name;
            if (pv.vt == VT_LPWSTR && pv.pwszVal) name = wide_to_utf8(pv.pwszVal);
            PropVariantClear(&pv);
            if (!name.empty()) return name;
        }
    }
    const std::string id = query_device_id(dev);
    return id.empty() ? "Unknown Audio Device" : id;
}

struct AudioDeviceSelection {
    std::mutex mu;
    bool loaded_from_ini = false;
    std::string preferred_id;  // empty = follow Windows default (eMultimedia)
    std::string active_id;
    std::string active_name;

    std::string preferred_locked() {
        if (!loaded_from_ini) {
            loaded_from_ini = true;
            preferred_id = host_settings().audio_device_id;
        }
        return preferred_id;
    }
};

std::shared_ptr<AudioDeviceSelection> audio_selection() {
    static auto sel = std::make_shared<AudioDeviceSelection>();
    return sel;
}

audio::StereoRingBuffer g_output_ring;

class WasapiOutput {
public:
    ~WasapiOutput() { stop(); }

    void ensure_started() {
        if (!audio::g_wasapi_enabled.load(std::memory_order_relaxed)) return;
        const char* mute = std::getenv("ARMSVR_AUDIO_MUTE");
        if (mute && *mute == '1') return;
        std::lock_guard<std::mutex> g(ctl_mu_);
        if (started_) return;
        started_ = true;
        state_ = std::make_shared<WorkerState>();
        state_->ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        state_->sel = audio_selection();
        worker_ = std::thread([st = state_]() { run_worker(st); });
    }

    void request_reopen() {
        std::lock_guard<std::mutex> g(ctl_mu_);
        if (!started_ || !state_) return;
        state_->device_changed.store(true, std::memory_order_release);
        if (state_->ev) SetEvent(state_->ev);
    }

    void stop() {
        std::shared_ptr<WorkerState> st;
        std::thread thr;
        {
            std::lock_guard<std::mutex> g(ctl_mu_);
            if (!started_) return;
            st = state_;
            thr = std::move(worker_);
            started_ = false;
        }
        if (st) {
            st->stop.store(true, std::memory_order_release);
            if (st->ev) SetEvent(st->ev);
            std::unique_lock<std::mutex> lk(st->done_mu);
            st->done_cv.wait_for(lk, std::chrono::milliseconds(500), [&] { return st->done; });
        }
        if (thr.joinable()) {
            if (st && st->done) thr.join();
            else thr.detach();
        }
        state_.reset();
    }

private:
    struct WorkerState {
        std::atomic<bool> stop{false};
        std::atomic<bool> device_changed{false};
        HANDLE ev = nullptr;
        std::shared_ptr<AudioDeviceSelection> sel;
        std::mutex done_mu;
        std::condition_variable done_cv;
        bool done = false;

        ~WorkerState() {
            if (ev) CloseHandle(ev);
        }
    };

    class DeviceNotificationClient final : public IMMNotificationClient {
    public:
        explicit DeviceNotificationClient(std::weak_ptr<WorkerState> st) : st_(std::move(st)) {}

        HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
            if (!ppv) return E_POINTER;
            if (std::memcmp(&riid, &kIidIUnknown, sizeof(GUID)) == 0 ||
                std::memcmp(&riid, &kIidIMMNotificationClient, sizeof(GUID)) == 0) {
                *ppv = static_cast<IMMNotificationClient*>(this);
                AddRef();
                return S_OK;
            }
            *ppv = nullptr;
            return E_NOINTERFACE;
        }

        ULONG STDMETHODCALLTYPE AddRef() override { return ref_.fetch_add(1, std::memory_order_relaxed) + 1; }

        ULONG STDMETHODCALLTYPE Release() override {
            const ULONG r = ref_.fetch_sub(1, std::memory_order_acq_rel) - 1;
            if (r == 0) delete this;
            return r;
        }

        HRESULT STDMETHODCALLTYPE OnDefaultDeviceChanged(EDataFlow flow, ERole role, LPCWSTR pwstrDefaultDeviceId) override {
            if (flow != eRender || role != eMultimedia) return S_OK;
            auto st = st_.lock();
            if (!st || st->stop.load(std::memory_order_acquire) || !st->sel) return S_OK;
            const std::string new_id = wide_to_utf8(pwstrDefaultDeviceId);
            bool should_reopen = false;
            {
                std::lock_guard<std::mutex> lk(st->sel->mu);
                const std::string pref = st->sel->preferred_locked();
                if (pref.empty() && new_id != st->sel->active_id) should_reopen = true;
            }
            if (should_reopen) {
                log("audio: Windows default eMultimedia output changed -> id=%s",
                    new_id.empty() ? "(none)" : new_id.c_str());
                st->device_changed.store(true, std::memory_order_release);
                if (st->ev) SetEvent(st->ev);
            }
            return S_OK;
        }

        HRESULT STDMETHODCALLTYPE OnDeviceStateChanged(LPCWSTR pwstrDeviceId, DWORD dwNewState) override {
            auto st = st_.lock();
            if (!st || st->stop.load(std::memory_order_acquire) || !st->sel) return S_OK;
            const std::string id = wide_to_utf8(pwstrDeviceId);
            bool should_reopen = false;
            {
                std::lock_guard<std::mutex> lk(st->sel->mu);
                const std::string pref = st->sel->preferred_locked();
                if (!id.empty() && id == st->sel->active_id && dwNewState != DEVICE_STATE_ACTIVE)
                    should_reopen = true;
                else if (st->sel->active_id.empty() && dwNewState == DEVICE_STATE_ACTIVE)
                    should_reopen = true;
                else if (!pref.empty() && id == pref && id != st->sel->active_id && dwNewState == DEVICE_STATE_ACTIVE)
                    should_reopen = true;
            }
            if (should_reopen) {
                st->device_changed.store(true, std::memory_order_release);
                if (st->ev) SetEvent(st->ev);
            }
            return S_OK;
        }

        HRESULT STDMETHODCALLTYPE OnDeviceAdded(LPCWSTR pwstrDeviceId) override {
            auto st = st_.lock();
            if (!st || st->stop.load(std::memory_order_acquire) || !st->sel) return S_OK;
            const std::string id = wide_to_utf8(pwstrDeviceId);
            bool should_reopen = false;
            {
                std::lock_guard<std::mutex> lk(st->sel->mu);
                const std::string pref = st->sel->preferred_locked();
                if (st->sel->active_id.empty() || (!pref.empty() && id == pref && id != st->sel->active_id))
                    should_reopen = true;
            }
            if (should_reopen) {
                st->device_changed.store(true, std::memory_order_release);
                if (st->ev) SetEvent(st->ev);
            }
            return S_OK;
        }

        HRESULT STDMETHODCALLTYPE OnDeviceRemoved(LPCWSTR pwstrDeviceId) override {
            auto st = st_.lock();
            if (!st || st->stop.load(std::memory_order_acquire) || !st->sel) return S_OK;
            const std::string id = wide_to_utf8(pwstrDeviceId);
            bool should_reopen = false;
            {
                std::lock_guard<std::mutex> lk(st->sel->mu);
                if (!id.empty() && id == st->sel->active_id) should_reopen = true;
            }
            if (should_reopen) {
                st->device_changed.store(true, std::memory_order_release);
                if (st->ev) SetEvent(st->ev);
            }
            return S_OK;
        }

        HRESULT STDMETHODCALLTYPE OnPropertyValueChanged(LPCWSTR, const PROPERTYKEY) override { return S_OK; }

    private:
        std::atomic<ULONG> ref_{1};
        std::weak_ptr<WorkerState> st_;
    };

    static bool is_ext_float(const WAVEFORMATEX* wf) {
        if (wf->wFormatTag == WAVE_FORMAT_IEEE_FLOAT && wf->wBitsPerSample == 32) return true;
        if (wf->wFormatTag == WAVE_FORMAT_EXTENSIBLE && wf->cbSize >= 22) {
            const auto* ext = reinterpret_cast<const WAVEFORMATEXTENSIBLE*>(wf);
            return std::memcmp(&ext->SubFormat, &kSubtypeIeeeFloat, sizeof(GUID)) == 0 && wf->wBitsPerSample == 32;
        }
        return false;
    }

    static bool is_supported_pcm(const WAVEFORMATEX* wf) {
        if (is_ext_float(wf)) return true;
        if (wf->wFormatTag == WAVE_FORMAT_PCM && (wf->wBitsPerSample == 16 || wf->wBitsPerSample == 32)) return true;
        if (wf->wFormatTag == WAVE_FORMAT_EXTENSIBLE && wf->cbSize >= 22) {
            const auto* ext = reinterpret_cast<const WAVEFORMATEXTENSIBLE*>(wf);
            return std::memcmp(&ext->SubFormat, &kSubtypePcm, sizeof(GUID)) == 0 &&
                   (wf->wBitsPerSample == 16 || wf->wBitsPerSample == 32);
        }
        return false;
    }

    static void run_worker(std::shared_ptr<WorkerState> st) {
        struct DoneGuard {
            std::shared_ptr<WorkerState> s;
            bool co_init = false;
            ~DoneGuard() {
                if (co_init) CoUninitialize();
                std::lock_guard<std::mutex> lk(s->done_mu);
                s->done = true;
                s->done_cv.notify_all();
            }
        } guard{st, false};

        const HRESULT hr_co = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        if (SUCCEEDED(hr_co)) guard.co_init = true;

        ComPtr<IMMDeviceEnumerator> enumerator;
        HRESULT hr = CoCreateInstance(kClsidMMDeviceEnumerator, nullptr, CLSCTX_ALL, kIidIMMDeviceEnumerator,
                                      reinterpret_cast<void**>(&enumerator.p));
        if (FAILED(hr) || !enumerator || !st->ev) {
            log("audio: WASAPI enumerator unavailable (hr=0x%08lx), running silent", static_cast<unsigned long>(hr));
            return;
        }

        ComPtr<DeviceNotificationClient> notify;
        notify.p = new DeviceNotificationClient(st);
        const bool notify_registered = SUCCEEDED(enumerator->RegisterEndpointNotificationCallback(notify.get()));
        struct NotifyGuard {
            IMMDeviceEnumerator* en = nullptr;
            IMMNotificationClient* cl = nullptr;
            bool reg = false;
            ~NotifyGuard() {
                if (reg && en && cl) en->UnregisterEndpointNotificationCallback(cl);
            }
        } notify_guard{enumerator.get(), notify.get(), notify_registered};

        HRESULT last_fail_hr = S_OK;
        while (!st->stop.load(std::memory_order_acquire)) {
            st->device_changed.store(false, std::memory_order_release);

            std::string pref_id;
            {
                std::lock_guard<std::mutex> lk(st->sel->mu);
                pref_id = st->sel->preferred_locked();
            }

            ComPtr<IMMDevice> device;
            bool used_default = true;
            if (!pref_id.empty()) {
                const std::wstring wid = utf8_to_wide(pref_id);
                if (SUCCEEDED(enumerator->GetDevice(wid.c_str(), &device.p)) && device) {
                    DWORD dev_state = 0;
                    if (FAILED(device->GetState(&dev_state)) || dev_state != DEVICE_STATE_ACTIVE) {
                        log("audio: preferred output device id=%s is not active (state=0x%lx), falling back to Windows default",
                            pref_id.c_str(), static_cast<unsigned long>(dev_state));
                        device.reset();
                    } else {
                        used_default = false;
                    }
                } else {
                    log("audio: preferred output device id=%s unavailable, falling back to Windows default", pref_id.c_str());
                }
            }

            if (!device) {
                used_default = true;
                hr = enumerator->GetDefaultAudioEndpoint(eRender, eMultimedia, &device.p);
                if (FAILED(hr) || !device) {
                    const HRESULT hr_c = enumerator->GetDefaultAudioEndpoint(eRender, eConsole, &device.p);
                    if (SUCCEEDED(hr_c) && device) {
                        log("audio: GetDefaultAudioEndpoint(eMultimedia) failed (hr=0x%08lx), using eConsole fallback",
                            static_cast<unsigned long>(hr));
                        hr = hr_c;
                    }
                }
            }

            ComPtr<IAudioClient> client;
            if (device) {
                hr = device->Activate(kIidIAudioClient, CLSCTX_ALL, nullptr, reinterpret_cast<void**>(&client.p));
            }
            if (!device || FAILED(hr) || !client) {
                {
                    std::lock_guard<std::mutex> lk(st->sel->mu);
                    st->sel->active_id.clear();
                    st->sel->active_name.clear();
                }
                if (hr != last_fail_hr) {
                    log("audio: WASAPI output unavailable (hr=0x%08lx), waiting for audio device...",
                        static_cast<unsigned long>(hr));
                    last_fail_hr = hr;
                }
                WaitForSingleObject(st->ev, 300);
                continue;
            }

            const std::string dev_id = query_device_id(device.get());
            const std::string dev_name = query_device_friendly_name(device.get());
            {
                std::lock_guard<std::mutex> lk(st->sel->mu);
                st->sel->active_id = dev_id;
                st->sel->active_name = dev_name;
            }

            const REFERENCE_TIME duration = 300000;  // 30 ms buffer
            const DWORD conv_flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM |
                                     AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;

            WAVEFORMATEX want{};
            want.wFormatTag = WAVE_FORMAT_IEEE_FLOAT;
            want.nChannels = 2;
            want.nSamplesPerSec = audio::kOutputSampleRate;
            want.wBitsPerSample = 32;
            want.nBlockAlign = 8;
            want.nAvgBytesPerSec = audio::kOutputSampleRate * 8;

            WAVEFORMATEX* mix_fmt = nullptr;
            std::uint32_t out_rate = audio::kOutputSampleRate;
            std::uint32_t out_ch = 2;
            std::uint32_t out_bits = 32;
            bool out_float = true;

            hr = client->Initialize(AUDCLNT_SHAREMODE_SHARED, conv_flags, duration, 0, &want, nullptr);
            if (FAILED(hr)) {
                WAVEFORMATEXTENSIBLE ext{};
                ext.Format = want;
                ext.Format.wFormatTag = WAVE_FORMAT_EXTENSIBLE;
                ext.Format.cbSize = sizeof(WAVEFORMATEXTENSIBLE) - sizeof(WAVEFORMATEX);
                ext.Samples.wValidBitsPerSample = 32;
                ext.dwChannelMask = 0x3;  // SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT
                ext.SubFormat = kSubtypeIeeeFloat;
                hr = client->Initialize(AUDCLNT_SHAREMODE_SHARED, conv_flags, duration, 0, &ext.Format, nullptr);
            }
            if (FAILED(hr)) {
                hr = client->GetMixFormat(&mix_fmt);
                if (SUCCEEDED(hr) && mix_fmt && is_supported_pcm(mix_fmt)) {
                    out_rate = mix_fmt->nSamplesPerSec;
                    out_ch = std::max<std::uint32_t>(1u, mix_fmt->nChannels);
                    out_bits = mix_fmt->wBitsPerSample;
                    out_float = is_ext_float(mix_fmt);
                    hr = client->Initialize(AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_EVENTCALLBACK, duration, 0, mix_fmt,
                                            nullptr);
                } else {
                    hr = FAILED(hr) ? hr : AUDCLNT_E_UNSUPPORTED_FORMAT;
                }
            }
            if (mix_fmt) CoTaskMemFree(mix_fmt);

            UINT32 buf_frames = 0;
            ComPtr<IAudioRenderClient> render;
            if (SUCCEEDED(hr)) hr = client->SetEventHandle(st->ev);
            if (SUCCEEDED(hr)) hr = client->GetBufferSize(&buf_frames);
            if (SUCCEEDED(hr)) hr = client->GetService(kIidIAudioRenderClient, reinterpret_cast<void**>(&render.p));
            if (FAILED(hr) || !render || buf_frames == 0) {
                if (hr != last_fail_hr) {
                    log("audio: WASAPI setup failed on \"%s\" (hr=0x%08lx), retrying...", dev_name.c_str(),
                        static_cast<unsigned long>(hr));
                    last_fail_hr = hr;
                }
                WaitForSingleObject(st->ev, 250);
                continue;
            }

            BYTE* init_dst = nullptr;
            if (SUCCEEDED(render->GetBuffer(buf_frames, &init_dst)) && init_dst) {
                std::memset(init_dst, 0, std::size_t(buf_frames) * out_ch * (out_bits / 8));
                render->ReleaseBuffer(buf_frames, AUDCLNT_BUFFERFLAGS_SILENT);
            }
            hr = client->Start();
            if (FAILED(hr)) {
                if (hr != last_fail_hr) {
                    log("audio: WASAPI Start failed on \"%s\" (hr=0x%08lx), retrying...", dev_name.c_str(),
                        static_cast<unsigned long>(hr));
                    last_fail_hr = hr;
                }
                WaitForSingleObject(st->ev, 250);
                continue;
            }

            last_fail_hr = S_OK;
            log("audio: WASAPI device \"%s\" [id=%s] (%s) — %u Hz, %u ch, %s%u, buffer %u frames", dev_name.c_str(),
                dev_id.c_str(), used_default ? "default:eMultimedia" : "selected", out_rate, out_ch,
                out_float ? "f" : "s", out_bits, buf_frames);

            std::vector<float> tmp_lr(std::size_t(buf_frames) * 2 + 64, 0.f);
            std::vector<float> resamp_lr;
            if (out_rate != audio::kOutputSampleRate) resamp_lr.resize(std::size_t(buf_frames) * 2 + 16, 0.f);
            double rs_phase = 0.0;
            float prev_l = 0.f, prev_r = 0.f, cur_l = 0.f, cur_r = 0.f;
            bool has_rs = false;
            bool invalidated = false;

            while (!st->stop.load(std::memory_order_acquire)) {
                if (st->device_changed.load(std::memory_order_acquire)) break;
                WaitForSingleObject(st->ev, 20);
                if (st->stop.load(std::memory_order_acquire)) break;
                if (st->device_changed.load(std::memory_order_acquire)) break;
                UINT32 pad = 0;
                hr = client->GetCurrentPadding(&pad);
                if (FAILED(hr)) {
                    log("audio: WASAPI GetCurrentPadding failed (hr=0x%08lx%s), reopening output",
                        static_cast<unsigned long>(hr), hr == AUDCLNT_E_DEVICE_INVALIDATED ? " DEVICE_INVALIDATED" : "");
                    invalidated = true;
                    break;
                }
                if (pad >= buf_frames) continue;
                const UINT32 avail = buf_frames - pad;
                BYTE* dst = nullptr;
                hr = render->GetBuffer(avail, &dst);
                if (FAILED(hr)) {
                    if (hr == AUDCLNT_E_DEVICE_INVALIDATED || hr == AUDCLNT_E_SERVICE_NOT_RUNNING) {
                        log("audio: WASAPI GetBuffer invalidated (hr=0x%08lx), reopening output",
                            static_cast<unsigned long>(hr));
                        invalidated = true;
                        break;
                    }
                    continue;
                }

                const float* src_lr = nullptr;
                if (out_rate == audio::kOutputSampleRate) {
                    if (tmp_lr.size() < std::size_t(avail) * 2) tmp_lr.resize(std::size_t(avail) * 2);
                    g_output_ring.pop(tmp_lr.data(), avail);
                    src_lr = tmp_lr.data();
                } else {
                    const double ratio = static_cast<double>(audio::kOutputSampleRate) / static_cast<double>(out_rate);
                    if (resamp_lr.size() < std::size_t(avail) * 2) resamp_lr.resize(std::size_t(avail) * 2);
                    const std::size_t need = static_cast<std::size_t>(std::ceil(rs_phase + ratio * avail)) + 4;
                    if (tmp_lr.size() < need * 2) tmp_lr.resize(need * 2);
                    std::size_t consumed = 0;
                    const std::size_t max_in = std::min(need, std::size_t{audio::kTickFrames} * 8);
                    g_output_ring.pop(tmp_lr.data(), max_in);
                    auto pull = [&]() {
                        prev_l = cur_l;
                        prev_r = cur_r;
                        if (consumed < max_in) {
                            cur_l = tmp_lr[consumed * 2];
                            cur_r = tmp_lr[consumed * 2 + 1];
                            ++consumed;
                        } else {
                            cur_l = cur_r = 0.f;
                        }
                        has_rs = true;
                    };
                    if (!has_rs) pull();
                    for (UINT32 i = 0; i < avail; ++i) {
                        while (rs_phase >= 1.0) {
                            pull();
                            rs_phase -= 1.0;
                        }
                        const float t = static_cast<float>(rs_phase);
                        resamp_lr[i * 2] = prev_l + (cur_l - prev_l) * t;
                        resamp_lr[i * 2 + 1] = prev_r + (cur_r - prev_r) * t;
                        rs_phase += ratio;
                    }
                    src_lr = resamp_lr.data();
                }

                if (out_float) {
                    auto* out = reinterpret_cast<float*>(dst);
                    for (UINT32 i = 0; i < avail; ++i) {
                        const float l = src_lr[i * 2], r = src_lr[i * 2 + 1];
                        if (out_ch == 1) out[i] = (l + r) * 0.5f;
                        else {
                            out[i * out_ch + 0] = l;
                            out[i * out_ch + 1] = r;
                            for (std::uint32_t ch = 2; ch < out_ch; ++ch) out[i * out_ch + ch] = 0.f;
                        }
                    }
                } else if (out_bits == 16) {
                    auto* out = reinterpret_cast<std::int16_t*>(dst);
                    for (UINT32 i = 0; i < avail; ++i) {
                        const float l = std::clamp(src_lr[i * 2], -1.f, 1.f);
                        const float r = std::clamp(src_lr[i * 2 + 1], -1.f, 1.f);
                        const auto sl = static_cast<std::int16_t>(std::lrintf(l * 32767.f));
                        const auto sr = static_cast<std::int16_t>(std::lrintf(r * 32767.f));
                        if (out_ch == 1) out[i] = static_cast<std::int16_t>((static_cast<int>(sl) + sr) / 2);
                        else {
                            out[i * out_ch + 0] = sl;
                            out[i * out_ch + 1] = sr;
                            for (std::uint32_t ch = 2; ch < out_ch; ++ch) out[i * out_ch + ch] = 0;
                        }
                    }
                } else {
                    auto* out = reinterpret_cast<std::int32_t*>(dst);
                    for (UINT32 i = 0; i < avail; ++i) {
                        const double l = std::clamp<double>(src_lr[i * 2], -1.0, 1.0);
                        const double r = std::clamp<double>(src_lr[i * 2 + 1], -1.0, 1.0);
                        const auto sl = static_cast<std::int32_t>(l * 2147483647.0);
                        const auto sr = static_cast<std::int32_t>(r * 2147483647.0);
                        if (out_ch == 1) out[i] = static_cast<std::int32_t>((static_cast<std::int64_t>(sl) + sr) / 2);
                        else {
                            out[i * out_ch + 0] = sl;
                            out[i * out_ch + 1] = sr;
                            for (std::uint32_t ch = 2; ch < out_ch; ++ch) out[i * out_ch + ch] = 0;
                        }
                    }
                }

                hr = render->ReleaseBuffer(avail, 0);
                if (hr == AUDCLNT_E_DEVICE_INVALIDATED || hr == AUDCLNT_E_SERVICE_NOT_RUNNING) {
                    log("audio: WASAPI ReleaseBuffer invalidated (hr=0x%08lx), reopening output",
                        static_cast<unsigned long>(hr));
                    invalidated = true;
                    break;
                }
            }
            client->Stop();
            render.reset();
            client.reset();
            device.reset();

            if (!st->stop.load(std::memory_order_acquire) && invalidated && !st->device_changed.load(std::memory_order_acquire))
                WaitForSingleObject(st->ev, 50);
        }
    }

    std::mutex ctl_mu_;
    bool started_ = false;
    std::shared_ptr<WorkerState> state_;
    std::thread worker_;
};

WasapiOutput g_wasapi;

std::int64_t steady_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Pool {
    std::uint64_t address = 0, size = 0;
    std::int32_t state = kPoolDetached;
};

constexpr int kMaxMixBuffers = 24;
constexpr int kMaxVoiceCh = 6;
constexpr int kMaxTickSamples = 1024;

struct MixNode {
    bool is_final = false;
    int buffer_count = 2;
    GuestAddr dst_mix = 0;
    float mix_volumes[kMaxMixBuffers][kMaxMixBuffers] = {};
    float buffers[kMaxMixBuffers][kMaxTickSamples] = {};
};

struct DeviceSink {
    bool active = false;
    GuestAddr final_mix = 0;
    int input_count = 2;
    std::int8_t inputs[kMaxVoiceCh] = {0, 1, 2, 3, 4, 5};
};

struct CircularSink {
    GuestAddr final_mix = 0;
    int input_count = 2;
    std::int8_t inputs[kMaxVoiceCh] = {0, 1, 2, 3, 4, 5};
    std::uint32_t sample_format = 2;
    std::vector<std::uint8_t> ring;
};

struct Voice {
    std::int32_t state = kVoiceStopped;
    std::int32_t sample_rate = 48000;
    std::int32_t channel_count = 1;
    std::int32_t format = 2;
    float volume = 1.f;
    float pitch = 1.f;
    GuestAddr dst_mix = 0;
    float mix_volumes[kMaxVoiceCh][kMaxMixBuffers] = {};
    std::int16_t adpcm_coeffs[16] = {};
    audio::BiquadFilter biquad[kMaxVoiceCh][2]{};
    std::int64_t played_samples = 0;
    double frac_pos = 0.0;
    float prev_sample[kMaxVoiceCh] = {};
    float cur_sample_f[kMaxVoiceCh] = {};
    bool has_prev = false;
    struct QueuedBuf {
        GuestAddr wavebuf_addr = 0;
        GuestAddr data_addr = 0;
        std::uint64_t data_size = 0;
        std::int32_t start_sample = 0;
        std::int32_t end_sample = 0;
        bool looping = false;
        bool end_of_stream = false;
        GuestAddr context_addr = 0;
        std::uint64_t context_size = 0;
        std::int32_t cur_sample = 0;
        bool initialized = false;
        audio::AdpcmState adpcm_st{};
        std::int32_t cached_frame_idx = -1;
        std::int16_t cached_frame[14] = {};
    };
    std::deque<QueuedBuf> pending;
    std::deque<GuestAddr> released;
};

struct RendererState {
    std::uint32_t sample_rate = 48000;
    std::uint32_t sample_count = audio::kTickFrames;
    bool running = false;
    float device_volume = 1.f;
} g_renderer;

struct OutBufEntry {
    GuestAddr addr = 0;
    std::int64_t ready_ns = 0;
};

std::mutex g_lock;
std::unordered_map<GuestAddr, Pool> g_pools;
std::unordered_map<GuestAddr, MixNode> g_mixes;
std::unordered_map<GuestAddr, Voice> g_voices;
DeviceSink g_device_sink;
std::unordered_map<GuestAddr, CircularSink> g_circ_sinks;
std::unordered_map<GuestAddr, std::deque<OutBufEntry>> g_out_buffers;
std::vector<float> g_mix_scratch;

void decode_adpcm_partial_frame(const std::uint8_t frame[8], int first_nibble, const std::int16_t coeffs[16],
                                audio::AdpcmState& st, std::int16_t out[14]) {
    const std::uint8_t hdr = frame[0];
    std::memset(out, 0, 14 * sizeof(std::int16_t));
    for (int k = std::max(0, first_nibble); k < 14; ++k) {
        const std::uint8_t b = frame[1 + k / 2];
        int nib = (k & 1) == 0 ? ((b >> 4) & 0x0F) : (b & 0x0F);
        if (nib >= 8) nib -= 16;
        out[k] = audio::decode_adpcm_nibble(hdr, nib, coeffs, st);
    }
}

bool read_next_voice_frame(const GuestMemory& m, Voice& v, float out_ch[kMaxVoiceCh]) {
    std::fill(out_ch, out_ch + kMaxVoiceCh, 0.f);
    while (!v.pending.empty()) {
        auto& qb = v.pending.front();
        if (!qb.initialized) {
            qb.initialized = true;
            qb.cur_sample = qb.start_sample;
            qb.cached_frame_idx = -1;
            qb.adpcm_st = {};
            if (v.format == 6 && qb.context_addr && qb.context_size >= 6 && m.contains(qb.context_addr, 6)) {
                qb.adpcm_st.yn1 = m.read<std::int16_t>(qb.context_addr + 2);
                qb.adpcm_st.yn2 = m.read<std::int16_t>(qb.context_addr + 4);
            }
        }
        if (qb.cur_sample >= qb.end_sample) {
            if (qb.looping && qb.end_sample > qb.start_sample) {
                qb.initialized = false;
                continue;
            }
            v.released.push_back(qb.wavebuf_addr);
            v.pending.pop_front();
            continue;
        }
        if (!qb.data_addr || qb.cur_sample < 0) {
            ++qb.cur_sample;
            ++v.played_samples;
            return true;
        }

        const int chs = std::clamp(v.channel_count, 1, kMaxVoiceCh);
        if (v.format == 6) {  // GC/DSP-ADPCM (mono: 14 samples per 8-byte frame)
            const std::int32_t frame_idx = qb.cur_sample / 14;
            const std::int32_t pos_in_frame = qb.cur_sample % 14;
            if (frame_idx != qb.cached_frame_idx) {
                const std::uint64_t byte_off = static_cast<std::uint64_t>(frame_idx) * 8ull;
                std::uint8_t raw[8]{};
                if (byte_off < qb.data_size) {
                    const std::uint64_t avail = std::min<std::uint64_t>(8ull, qb.data_size - byte_off);
                    if (m.contains(qb.data_addr + byte_off, avail))
                        std::memcpy(raw, m.host(qb.data_addr + byte_off), static_cast<std::size_t>(avail));
                }
                if (qb.cur_sample == qb.start_sample && pos_in_frame != 0)
                    decode_adpcm_partial_frame(raw, pos_in_frame, v.adpcm_coeffs, qb.adpcm_st, qb.cached_frame);
                else
                    audio::decode_adpcm_frame(raw, v.adpcm_coeffs, qb.adpcm_st, qb.cached_frame);
                qb.cached_frame_idx = frame_idx;
            }
            const float s = static_cast<float>(qb.cached_frame[pos_in_frame]) / 32768.f;
            out_ch[0] = s;
        } else {
            const std::uint64_t bps = v.format == 1 ? 1 : v.format == 3 ? 3 : (v.format == 4 || v.format == 5) ? 4 : 2;
            const std::uint64_t byte_off = static_cast<std::uint64_t>(qb.cur_sample) * static_cast<std::uint64_t>(chs) * bps;
            if (byte_off + bps * chs <= qb.data_size && m.contains(qb.data_addr + byte_off, bps * chs)) {
                const std::uint8_t* p = m.host(qb.data_addr + byte_off);
                for (int ch = 0; ch < chs; ++ch) {
                    const std::uint8_t* sp = p + static_cast<std::size_t>(ch) * bps;
                    if (v.format == 1) {
                        out_ch[ch] = static_cast<float>(static_cast<std::int8_t>(sp[0])) / 128.f;
                    } else if (v.format == 3) {
                        const std::int32_t s24 =
                            sp[0] | (static_cast<std::int32_t>(sp[1]) << 8) | (static_cast<std::int32_t>(static_cast<std::int8_t>(sp[2])) << 16);
                        out_ch[ch] = static_cast<float>(s24) / 8388608.f;
                    } else if (v.format == 4) {
                        std::int32_t s32;
                        std::memcpy(&s32, sp, 4);
                        out_ch[ch] = static_cast<float>(static_cast<double>(s32) / 2147483648.0);
                    } else if (v.format == 5) {
                        float sf;
                        std::memcpy(&sf, sp, 4);
                        out_ch[ch] = std::isfinite(sf) ? sf : 0.f;
                    } else {
                        std::int16_t s16;
                        std::memcpy(&s16, sp, 2);
                        out_ch[ch] = static_cast<float>(s16) / 32768.f;
                    }
                }
            }
        }

        ++qb.cur_sample;
        ++v.played_samples;
        if (qb.cur_sample >= qb.end_sample) {
            if (qb.looping && qb.end_sample > qb.start_sample) {
                qb.initialized = false;
            } else {
                v.released.push_back(qb.wavebuf_addr);
                v.pending.pop_front();
            }
        }
        return true;
    }
    return false;
}

void accumulate_submix(GuestAddr node_addr, int n, std::unordered_map<GuestAddr, int>& visit_state, int depth) {
    if (!node_addr || depth > 16) return;
    auto it = g_mixes.find(node_addr);
    if (it == g_mixes.end()) return;
    auto& st = visit_state[node_addr];
    if (st == 2 || st == 1) return;
    st = 1;
    MixNode& src = it->second;
    if (!src.is_final && src.dst_mix && src.dst_mix != node_addr) {
        if (auto dit = g_mixes.find(src.dst_mix); dit != g_mixes.end()) {
            MixNode& dst = dit->second;
            const int sc_cnt = std::clamp(src.buffer_count, 0, kMaxMixBuffers);
            const int dc_cnt = std::clamp(dst.buffer_count, 0, kMaxMixBuffers);
            for (int sc = 0; sc < sc_cnt; ++sc) {
                for (int dc = 0; dc < dc_cnt; ++dc) {
                    const float vol = src.mix_volumes[sc][dc];
                    if (vol == 0.f) continue;
                    for (int i = 0; i < n; ++i) dst.buffers[dc][i] += src.buffers[sc][i] * vol;
                }
            }
            accumulate_submix(src.dst_mix, n, visit_state, depth + 1);
        }
    }
    st = 2;
}

void render_audio_tick(const GuestMemory& m) {
    const int n = std::clamp<int>(static_cast<int>(g_renderer.sample_count), 1, kMaxTickSamples);
    const double out_sr = static_cast<double>(std::max<std::uint32_t>(8000, g_renderer.sample_rate));

    for (auto& [_, mix] : g_mixes) {
        const int bc = std::clamp(mix.buffer_count, 0, kMaxMixBuffers);
        for (int b = 0; b < bc; ++b) std::memset(mix.buffers[b], 0, static_cast<std::size_t>(n) * sizeof(float));
    }

    for (auto& [_, v] : g_voices) {
        if (v.state != kVoiceStarted || v.pending.empty()) continue;
        MixNode* dst_mix = nullptr;
        if (v.dst_mix) {
            if (auto mit = g_mixes.find(v.dst_mix); mit != g_mixes.end()) dst_mix = &mit->second;
        }
        const int dst_cnt = dst_mix ? std::clamp(dst_mix->buffer_count, 0, kMaxMixBuffers) : 0;
        const int chs = std::clamp(v.channel_count, 1, kMaxVoiceCh);
        const double step = (static_cast<double>(std::max<std::int32_t>(1, v.sample_rate)) / out_sr) *
                            std::clamp<double>(static_cast<double>(v.pitch), 1.0 / 16.0, 16.0);

        for (int i = 0; i < n; ++i) {
            if (!v.has_prev) {
                if (!read_next_voice_frame(m, v, v.prev_sample)) break;
                if (!read_next_voice_frame(m, v, v.cur_sample_f))
                    std::copy(v.prev_sample, v.prev_sample + chs, v.cur_sample_f);
                v.has_prev = true;
                v.frac_pos = 0.0;
            }
            while (v.frac_pos >= 1.0) {
                std::copy(v.cur_sample_f, v.cur_sample_f + chs, v.prev_sample);
                if (!read_next_voice_frame(m, v, v.cur_sample_f)) {
                    std::fill(v.cur_sample_f, v.cur_sample_f + chs, 0.f);
                    v.frac_pos = 0.0;
                    break;
                }
                v.frac_pos -= 1.0;
            }
            const float t = static_cast<float>(v.frac_pos);
            for (int sc = 0; sc < chs; ++sc) {
                float s = (v.prev_sample[sc] + (v.cur_sample_f[sc] - v.prev_sample[sc]) * t) * v.volume;
                s = v.biquad[sc][0].process(s);
                s = v.biquad[sc][1].process(s);
                if (dst_mix) {
                    for (int dc = 0; dc < dst_cnt; ++dc) {
                        const float mv = v.mix_volumes[sc][dc];
                        if (mv != 0.f) dst_mix->buffers[dc][i] += s * mv;
                    }
                }
            }
            v.frac_pos += step;
            if (v.pending.empty() && v.cur_sample_f[0] == 0.f) {
                v.has_prev = false;
                break;
            }
        }
    }

    std::unordered_map<GuestAddr, int> visit_state;
    for (const auto& [addr, mix] : g_mixes)
        if (!mix.is_final) accumulate_submix(addr, n, visit_state, 0);

    // Push stereo output from FinalMix / DeviceSink.
    g_mix_scratch.assign(static_cast<std::size_t>(n) * 2, 0.f);
    MixNode* fin = nullptr;
    if (g_device_sink.active && g_device_sink.final_mix) {
        if (auto it = g_mixes.find(g_device_sink.final_mix); it != g_mixes.end()) fin = &it->second;
    }
    if (!fin) {
        for (auto& [_, mix] : g_mixes)
            if (mix.is_final) {
                fin = &mix;
                break;
            }
    }
    if (fin) {
        const int ic = g_device_sink.active ? g_device_sink.input_count : std::min(2, fin->buffer_count);
        const auto buf_at = [&](int slot, int sample) -> float {
            if (slot < 0 || slot >= ic || slot >= kMaxVoiceCh) return 0.f;
            const int b = g_device_sink.active ? static_cast<int>(g_device_sink.inputs[slot]) : slot;
            if (b < 0 || b >= fin->buffer_count || b >= kMaxMixBuffers) return 0.f;
            return fin->buffers[b][sample];
        };
        const float master = g_renderer.device_volume;
        auto soft_clip = [](float x) -> float {
            if (!std::isfinite(x)) return 0.f;
            if (x > 0.95f || x < -0.95f) return std::tanh(x);
            return x;
        };
        for (int i = 0; i < n; ++i) {
            float l = 0.f, r = 0.f;
            if (ic >= 6) {
                // ITU 5.1 downmix: [0]=FL, [1]=FR, [2]=FC, [3]=LFE, [4]=RL, [5]=RR
                const float fc = buf_at(2, i), lfe = buf_at(3, i);
                l = buf_at(0, i) + 0.7071f * fc + 0.7071f * buf_at(4, i) + 0.5f * lfe;
                r = buf_at(1, i) + 0.7071f * fc + 0.7071f * buf_at(5, i) + 0.5f * lfe;
            } else if (ic >= 2) {
                l = buf_at(0, i);
                r = buf_at(1, i);
            } else if (ic == 1) {
                l = r = buf_at(0, i);
            }
            g_mix_scratch[static_cast<std::size_t>(i) * 2] = soft_clip(l * master);
            g_mix_scratch[static_cast<std::size_t>(i) * 2 + 1] = soft_clip(r * master);
        }

        // Feed any CircularBufferSink if registered.
        for (auto& [_, cs] : g_circ_sinks) {
            if (cs.final_mix != g_device_sink.final_mix && fin != &g_mixes[cs.final_mix]) continue;
            const int ccnt = std::max(1, cs.input_count);
            for (int i = 0; i < n; ++i) {
                for (int ch = 0; ch < ccnt; ++ch) {
                    const int bi = cs.inputs[ch];
                    const float val = (bi >= 0 && bi < fin->buffer_count) ? std::clamp(fin->buffers[bi][i], -1.f, 1.f) : 0.f;
                    const auto s16 = static_cast<std::int16_t>(std::lrintf(val * 32767.f));
                    cs.ring.push_back(static_cast<std::uint8_t>(s16 & 0xFF));
                    cs.ring.push_back(static_cast<std::uint8_t>((s16 >> 8) & 0xFF));
                }
            }
            constexpr std::size_t kMaxCirc = 48000 * 4;
            if (cs.ring.size() > kMaxCirc) cs.ring.erase(cs.ring.begin(), cs.ring.begin() + (cs.ring.size() - kMaxCirc));
        }
    }
    if (g_renderer.running) g_output_ring.push(g_mix_scratch.data(), static_cast<std::size_t>(n));
}

// "_ZN2nn5audio" / "_ZNK2nn5audio" + <len><name>... -> identifiers
std::vector<std::string> identifiers(const std::string& mangled) {
    std::size_t p = mangled.rfind("_ZNK", 0) == 0 ? 4 : 3;
    p += 9;  // "2nn5audio"
    std::vector<std::string> ids;
    while (p < mangled.size() && std::isdigit(static_cast<unsigned char>(mangled[p]))) {
        std::size_t n = 0;
        while (std::isdigit(static_cast<unsigned char>(mangled[p]))) n = n * 10 + (mangled[p++] - '0');
        ids.push_back(mangled.substr(p, n));
        p += n;
    }
    return ids;
}

void audio_call(GuestContext& c, GuestMemory& m, const std::string& name) {
    const auto ids = identifiers(name);
    const std::string fn = ids.empty() ? "" : ids.back();
    const GuestAddr a0 = c.x[0], a1 = c.x[1], a2 = c.x[2], a3 = c.x[3];
    const GuestAddr a4 = c.x[4], a6 = c.x[6], a7 = c.x[7];
    const float f0 = c.s(0);
    c.x[0] = 0;
    if (ids.size() > 1) return;  // class methods such as PerformanceInfo::*
    std::lock_guard<std::mutex> g(g_lock);

    // ---- renderer: sizes, setup, update event ----
    if (fn == "GetAudioRendererWorkBufferSize") c.x[0] = 0x800000;
    else if (fn == "GetAudioRendererConfigWorkBufferSize") c.x[0] = 0x100000;
    else if (fn.rfind("GetRequiredBufferSizeFor", 0) == 0) c.x[0] = 0x10000;
    else if (fn == "InitializeAudioRendererParameter") {
        if (m.contains(a0, 8)) m.write<std::int32_t>(a0, 48000), m.write<std::int32_t>(a0 + 4, 240);
    } else if (fn == "IsValidAudioRendererParameter") c.x[0] = 1;
    else if (fn == "OpenAudioRenderer") {  // Result (handle*, SystemEvent*, param, workbuf, size)
        if (m.contains(a2, 8)) {
            const std::uint32_t sr = m.read<std::uint32_t>(a2);
            const std::uint32_t sc = m.read<std::uint32_t>(a2 + 4);
            if (sr >= 8000 && sr <= 96000) g_renderer.sample_rate = sr;
            if (sc >= 64 && sc <= static_cast<std::uint32_t>(kMaxTickSamples)) g_renderer.sample_count = sc;
        }
        if (m.contains(a0, 8)) m.write<std::uint64_t>(a0, 1);
        register_periodic_event(a1, kUpdatePeriodNs);
    } else if (fn == "StartAudioRenderer") {
        g_renderer.running = true;
        g_wasapi.ensure_started();
    } else if (fn == "StopAudioRenderer" || fn == "CloseAudioRenderer") {
        g_renderer.running = false;
    } else if (fn == "SetAudioDeviceOutputVolume") {
        if (std::isfinite(f0)) g_renderer.device_volume = std::clamp(f0, 0.f, 2.f);
    }
    // ---- mixes & sinks ----
    else if (fn == "AcquireFinalMix") {  // bool (config, FinalMixType*, int bufferCount)
        MixNode& mn = g_mixes[a1];
        mn = {};
        mn.is_final = true;
        mn.buffer_count = std::clamp<int>(static_cast<std::int32_t>(a2), 1, kMaxMixBuffers);
        c.x[0] = 1;
    } else if (fn == "AcquireSubMix") {  // bool (config, SubMixType*, int sampleRate, int bufferCount)
        MixNode& mn = g_mixes[a1];
        mn = {};
        mn.is_final = false;
        mn.buffer_count = std::clamp<int>(static_cast<std::int32_t>(a3), 1, kMaxMixBuffers);
        c.x[0] = 1;
    } else if (fn == "SetSubMixDestination") {  // (config, src SubMix, dst SubMix/FinalMix)
        g_mixes[a1].dst_mix = a2;
    } else if (fn == "SetSubMixMixVolume") {  // (src, dst, float vol, int srcIdx, int dstIdx)
        const int si = static_cast<std::int32_t>(a2), di = static_cast<std::int32_t>(a3);
        if (si >= 0 && si < kMaxMixBuffers && di >= 0 && di < kMaxMixBuffers && std::isfinite(f0))
            g_mixes[a0].mix_volumes[si][di] = f0;
    } else if (fn == "AddDeviceSink") {  // Result (config, sink, finalMix, const int8_t* input, int inputCount, const char* name)
        g_device_sink = {};
        g_device_sink.active = true;
        g_device_sink.final_mix = a2;
        g_device_sink.input_count = std::clamp<int>(static_cast<std::int32_t>(a4), 1, kMaxVoiceCh);
        for (int i = 0; i < g_device_sink.input_count; ++i)
            g_device_sink.inputs[i] = m.contains(a3 + i, 1) ? m.read<std::int8_t>(a3 + i) : static_cast<std::int8_t>(i);
    } else if (fn == "AddCircularBufferSink") {  // Result (cfg, sink, finalMix, const int8_t* input, int count, void*, size_t, SampleFormat)
        CircularSink& cs = g_circ_sinks[a1];
        cs = {};
        cs.final_mix = a2;
        cs.input_count = std::clamp<int>(static_cast<std::int32_t>(a4), 1, kMaxVoiceCh);
        cs.sample_format = static_cast<std::uint32_t>(a7);
        for (int i = 0; i < cs.input_count; ++i)
            cs.inputs[i] = m.contains(a3 + i, 1) ? m.read<std::int8_t>(a3 + i) : static_cast<std::int8_t>(i);
    } else if (fn == "ReadCircularBufferSink") {  // size_t (sink*, void* out, size_t size)
        const auto it = g_circ_sinks.find(a0);
        if (it != g_circ_sinks.end() && a1 && a2 > 0) {
            const std::size_t n = std::min<std::size_t>(a2, it->second.ring.size());
            if (n > 0 && m.contains(a1, n)) {
                std::memcpy(m.host(a1), it->second.ring.data(), n);
                it->second.ring.erase(it->second.ring.begin(), it->second.ring.begin() + static_cast<std::ptrdiff_t>(n));
                c.x[0] = n;
            }
        }
    } else if (fn == "IsAuxRemovable" || fn == "IsVoiceValid") {
        c.x[0] = 1;
    }
    // ---- voices ----
    else if (fn == "AcquireVoiceSlot") {  // bool (cfg, VoiceType*, sr, ch, format, prio, behaviorParam, paramSize)
        Voice v{};
        const std::int32_t sr = static_cast<std::int32_t>(a2);
        const std::int32_t ch = static_cast<std::int32_t>(a3);
        const std::int32_t fmt = static_cast<std::int32_t>(a4);
        v.state = kVoiceStopped;
        v.sample_rate = sr > 0 ? sr : 48000;
        v.channel_count = std::clamp(ch, 1, kMaxVoiceCh);
        v.format = fmt;
        if (fmt == 6 && a6 && a7 >= 32 && m.contains(a6, 32))
            std::memcpy(v.adpcm_coeffs, m.host(a6), sizeof(v.adpcm_coeffs));
        g_voices[a1] = std::move(v);
        c.x[0] = 1;
    } else if (fn == "ReleaseVoiceSlot") {
        g_voices.erase(a1);
    } else if (fn == "SetVoiceDestination") {  // (cfg, VoiceType*, SubMix/FinalMix*)
        g_voices[a1].dst_mix = a2;
    } else if (fn == "SetVoicePlayState") {
        auto& v = g_voices[a0];
        v.state = static_cast<std::int32_t>(a1);
        if (v.state == kVoiceStopped) {
            v.played_samples = 0;
            v.frac_pos = 0.0;
            v.has_prev = false;
            for (auto& ch_bq : v.biquad)
                for (auto& bq : ch_bq) bq.reset_state();
        }
    } else if (fn == "SetVoiceVolume") {
        if (std::isfinite(f0)) g_voices[a0].volume = std::clamp(f0, 0.f, 128.f);
    } else if (fn == "SetVoicePitch") {
        if (std::isfinite(f0)) g_voices[a0].pitch = std::clamp(f0, 1.f / 16.f, 16.f);
    } else if (fn == "SetVoiceMixVolume") {  // (voice, mix, float vol, int srcIdx, int dstIdx)
        const int si = static_cast<std::int32_t>(a2), di = static_cast<std::int32_t>(a3);
        if (si >= 0 && si < kMaxVoiceCh && di >= 0 && di < kMaxMixBuffers && std::isfinite(f0))
            g_voices[a0].mix_volumes[si][di] = f0;
    } else if (fn == "SetVoiceBiquadFilterParameter") {  // (voice, int idx, const BiquadFilterParameter*)
        const int idx = static_cast<std::int32_t>(a1);
        if (idx >= 0 && idx < 2 && a2 && m.contains(a2, 12)) {
            auto& v = g_voices[a0];
            const bool en = m.read<std::uint8_t>(a2) != 0;
            constexpr float kScale = 1.0f / 16384.0f;
            const float b0 = static_cast<float>(m.read<std::int16_t>(a2 + 2)) * kScale;
            const float b1 = static_cast<float>(m.read<std::int16_t>(a2 + 4)) * kScale;
            const float b2 = static_cast<float>(m.read<std::int16_t>(a2 + 6)) * kScale;
            const float da0 = static_cast<float>(m.read<std::int16_t>(a2 + 8)) * kScale;
            const float da1 = static_cast<float>(m.read<std::int16_t>(a2 + 10)) * kScale;
            for (int ch = 0; ch < kMaxVoiceCh; ++ch) {
                auto& f = v.biquad[ch][idx];
                f.enabled = en;
                f.b0 = b0;
                f.b1 = b1;
                f.b2 = b2;
                f.a0 = da0;
                f.a1 = da1;
                if (!en) f.reset_state();
            }
        }
    } else if (fn == "GetVoicePlayState") {
        const auto it = g_voices.find(a0);
        c.x[0] = it == g_voices.end() ? kVoiceStopped : it->second.state;
    } else if (fn == "GetVoicePlayedSampleCount") {
        const auto it = g_voices.find(a0);
        c.x[0] = it == g_voices.end() ? 0 : static_cast<std::uint64_t>(it->second.played_samples);
    } else if (fn == "AppendWaveBuffer") {  // bool (VoiceType*, const WaveBuffer*)
        if (m.contains(a1, 0x20)) {
            Voice::QueuedBuf qb{};
            qb.wavebuf_addr = a1;
            qb.data_addr = m.read<std::uint64_t>(a1 + 0x00);
            qb.data_size = m.read<std::uint64_t>(a1 + 0x08);
            qb.start_sample = m.read<std::int32_t>(a1 + 0x10);
            qb.end_sample = m.read<std::int32_t>(a1 + 0x14);
            qb.looping = m.read<std::uint8_t>(a1 + 0x18) != 0;
            qb.end_of_stream = m.read<std::uint8_t>(a1 + 0x19) != 0;
            if (m.contains(a1, 0x30)) {
                qb.context_addr = m.read<std::uint64_t>(a1 + 0x20);
                qb.context_size = m.read<std::uint64_t>(a1 + 0x28);
            }
            if (qb.end_sample <= qb.start_sample) {
                qb.start_sample = 0;
                qb.end_sample = static_cast<std::int32_t>(audio::kTickFrames);
            }
            g_voices[a0].pending.push_back(qb);
        }
        c.x[0] = 1;
    } else if (fn == "GetReleasedWaveBuffer") {
        auto it = g_voices.find(a0);
        if (it != g_voices.end() && !it->second.released.empty()) {
            c.x[0] = it->second.released.front();
            it->second.released.pop_front();
        }
    } else if (fn == "RequestUpdateAudioRenderer") {
        render_audio_tick(m);
    }
    // ---- memory pools ----
    else if (fn == "AcquireMemoryPool") {  // bool (config, MemoryPoolType*, void* buffer, size_t size)
        g_pools[a1] = {a2, a3, kPoolDetached};
        c.x[0] = 1;
    } else if (fn == "ReleaseMemoryPool") c.x[0] = g_pools.erase(a1) != 0;
    else if (fn == "RequestAttachMemoryPool") g_pools[a0].state = kPoolAttached, c.x[0] = 1;
    else if (fn == "RequestDetachMemoryPool") g_pools[a0].state = kPoolDetached, c.x[0] = 1;
    else if (fn == "GetMemoryPoolState") c.x[0] = g_pools[a0].state;
    else if (fn == "IsMemoryPoolAttached") c.x[0] = g_pools[a0].state == kPoolAttached;
    else if (fn == "GetMemoryPoolAddress") c.x[0] = g_pools[a0].address;
    else if (fn == "GetMemoryPoolSize") c.x[0] = g_pools[a0].size;
    // ---- audio out ----
    else if (fn == "ListAudioDeviceName") {  // int (AudioDeviceName*, int count): one device, "MainOut"
        if (static_cast<std::int32_t>(a1) > 0 && m.contains(a0, 0x80))
            std::memset(m.host(a0), 0, 0x80), std::memcpy(m.host(a0), "MainOut", 8);
        c.x[0] = static_cast<std::int32_t>(a1) > 0 ? 1 : 0;
    } else if (fn == "GetActiveChannelCount" || fn == "GetAudioOutChannelCount") c.x[0] = 2;
    else if (fn == "GetAudioOutSampleRate") c.x[0] = 48000;
    else if (fn == "GetAudioOutSampleFormat") c.x[0] = 2;  // PcmInt16
    else if (fn == "GetSampleByteSize") c.x[0] = a0 == 1 ? 1 : a0 == 3 ? 3 : a0 == 4 || a0 == 5 ? 4 : 2;
    else if (fn == "StartAudioOut") {
        g_wasapi.ensure_started();
    } else if (fn == "SetAudioOutBufferInfo") {  // (AudioOutBuffer*, void* data, size_t capacity, size_t size)
        if (m.contains(a0, 40)) {
            std::memset(m.host(a0), 0, 40);
            m.write<std::uint64_t>(a0 + 8, a1), m.write<std::uint64_t>(a0 + 16, a2), m.write<std::uint64_t>(a0 + 24, a3);
        }
    } else if (fn == "GetAudioOutBufferDataPointer") c.x[0] = m.contains(a0, 40) ? m.read<std::uint64_t>(a0 + 8) : 0;
    else if (fn == "GetAudioOutBufferDataSize") c.x[0] = m.contains(a0, 40) ? m.read<std::uint64_t>(a0 + 24) : 0;
    else if (fn == "AppendAudioOutBuffer") {
        std::int64_t dur_ns = 0;
        if (m.contains(a1, 40)) {
            const GuestAddr ptr = m.read<std::uint64_t>(a1 + 8);
            const std::uint64_t sz = m.read<std::uint64_t>(a1 + 24);
            if (ptr && sz >= 4 && sz <= (4u << 20) && m.contains(ptr, sz)) {
                const std::size_t frames = static_cast<std::size_t>(sz / 4);
                std::vector<float> tmp(frames * 2);
                const auto* pcm = reinterpret_cast<const std::int16_t*>(m.host(ptr));
                const float vol = g_renderer.device_volume;
                for (std::size_t i = 0; i < frames * 2; ++i)
                    tmp[i] = std::clamp(static_cast<float>(pcm[i]) / 32768.f * vol, -1.f, 1.f);
                g_output_ring.push(tmp.data(), frames);
                dur_ns = static_cast<std::int64_t>(frames) * 1'000'000'000LL / 48000LL;
            }
        }
        auto& q = g_out_buffers[a0];
        const std::int64_t now = steady_now_ns();
        const std::int64_t base = q.empty() ? now : std::max(now, q.back().ready_ns);
        q.push_back({a1, base + dur_ns});
    } else if (fn == "GetReleasedAudioOutBuffer") {
        auto& q = g_out_buffers[a0];
        if (!q.empty()) {
            const bool immediate = !audio::g_wasapi_enabled.load(std::memory_order_relaxed) || q.size() > 4 ||
                                   steady_now_ns() >= q.front().ready_ns;
            if (immediate) {
                c.x[0] = q.front().addr;
                q.pop_front();
            }
        }
    }
}

}  // namespace

namespace audio {

std::vector<AudioOutputDevice> enumerate_output_devices() {
    std::vector<AudioOutputDevice> list;
    const HRESULT hr_co = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    const bool did_co_init = SUCCEEDED(hr_co);
    struct CoGuard {
        bool init = false;
        ~CoGuard() {
            if (init) CoUninitialize();
        }
    } co_guard{did_co_init};

    ComPtr<IMMDeviceEnumerator> enumerator;
    if (FAILED(CoCreateInstance(kClsidMMDeviceEnumerator, nullptr, CLSCTX_ALL, kIidIMMDeviceEnumerator,
                                reinterpret_cast<void**>(&enumerator.p))) ||
        !enumerator)
        return list;

    std::string default_id;
    {
        ComPtr<IMMDevice> def_dev;
        if (SUCCEEDED(enumerator->GetDefaultAudioEndpoint(eRender, eMultimedia, &def_dev.p)) && def_dev)
            default_id = query_device_id(def_dev.get());
    }

    ComPtr<IMMDeviceCollection> coll;
    if (FAILED(enumerator->EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE, &coll.p)) || !coll) return list;
    UINT count = 0;
    if (FAILED(coll->GetCount(&count))) return list;
    list.reserve(count);
    for (UINT i = 0; i < count; ++i) {
        ComPtr<IMMDevice> dev;
        if (FAILED(coll->Item(i, &dev.p)) || !dev) continue;
        std::string id = query_device_id(dev.get());
        if (id.empty()) continue;
        std::string name = query_device_friendly_name(dev.get());
        const bool is_def = (!default_id.empty() && id == default_id);
        list.push_back({std::move(id), std::move(name), is_def});
    }
    return list;
}

void set_preferred_output_device(const std::string& device_id) {
    bool changed = false;
    {
        auto sel = audio_selection();
        std::lock_guard<std::mutex> lk(sel->mu);
        const std::string prev = sel->preferred_locked();
        if (prev != device_id || sel->active_id != device_id) changed = true;
        sel->preferred_id = device_id;
    }
    if (changed) {
        log("audio: preferred output device set to %s",
            device_id.empty() ? "Windows default (eMultimedia)" : device_id.c_str());
        g_wasapi.request_reopen();
    }
}

std::string preferred_output_device() {
    auto sel = audio_selection();
    std::lock_guard<std::mutex> lk(sel->mu);
    return sel->preferred_locked();
}

std::string active_output_device_name() {
    auto sel = audio_selection();
    std::lock_guard<std::mutex> lk(sel->mu);
    return sel->active_name;
}

void set_wasapi_enabled(bool enabled) {
    g_wasapi_enabled.store(enabled, std::memory_order_relaxed);
    if (!enabled) g_wasapi.stop();
}

std::size_t pop_output_for_test(float* out_lr, std::size_t max_frames) {
    return g_output_ring.pop(out_lr, max_frames);
}

void reset_audio_state_for_test() {
    std::lock_guard<std::mutex> g(g_lock);
    g_pools.clear();
    g_mixes.clear();
    g_voices.clear();
    g_device_sink = {};
    g_circ_sinks.clear();
    g_out_buffers.clear();
    g_renderer = {};
    g_output_ring.clear();
}

}  // namespace audio

void register_nn_audio(HleTable& t) {
    t.add_prefix("_ZN2nn5audio", audio_call);
    t.add_prefix("_ZNK2nn5audio", audio_call);
}

}  // namespace armsvr

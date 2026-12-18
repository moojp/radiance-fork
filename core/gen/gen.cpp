/* gen.cpp -- the request side of image generation: the ticket a caller waits on, the sampler's
 * schedule, and the generator's sequence built from a conditioning prompt (gen.h). */
#include "gen.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace rad {
namespace gen {

/* ================================================================== the schedule */
/* The standard normal's quantile in f64, as torch.special.ndtri: Acklam's rational
 * approximation (relative error 1.2e-9), then one Halley step on erfc, which takes it to the
 * last few ulps. -inf at 0, +inf at 1. */
double ndtri(double p) {
    if (!(p > 0.0)) return -HUGE_VAL;
    if (!(p < 1.0)) return HUGE_VAL;
    static const double a[] = { -3.969683028665376e+01, 2.209460984245205e+02,
                                -2.759285104469687e+02, 1.383577518672690e+02,
                                -3.066479806614716e+01, 2.506628277459239e+00 };
    static const double b[] = { -5.447609879822406e+01, 1.615858368580409e+02,
                                -1.556989798598866e+02, 6.680131188771972e+01,
                                -1.328068155288572e+01 };
    static const double c[] = { -7.784894002430293e-03, -3.223964580411365e-01,
                                -2.400758277161838e+00, -2.549732539343734e+00,
                                4.374664141464968e+00, 2.938163982698783e+00 };
    static const double e[] = { 7.784695709041462e-03, 3.224671290700398e-01,
                                2.445134137142996e+00, 3.754408661907416e+00 };
    const double lo = 0.02425;
    double x;
    if (p < lo || p > 1.0 - lo) {
        const double q = std::sqrt(-2.0 * std::log(p < lo ? p : 1.0 - p));
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((e[0] * q + e[1]) * q + e[2]) * q + e[3]) * q + 1.0);
        if (p > 1.0 - lo) x = -x;
    } else {
        const double q = p - 0.5, r = q * q;
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
    }
    const double err = 0.5 * std::erfc(-x / std::sqrt(2.0)) - p;
    const double u = err * 2.5066282746310002 /* sqrt(2 pi) */ * std::exp(0.5 * x * x);
    return x - u / (1.0 + 0.5 * x * u);
}

/* diffusers' FLUX.2 compute_empirical_mu: two fits of mu against the image's token count, at 10
 * and at 200 steps, interpolated linearly in the step count; past 4300 tokens the 200-step fit
 * alone. */
double empirical_mu(int64_t tokens, int32_t steps) {
    const double a1 = 8.73809524e-05, b1 = 1.89833333;
    const double a2 = 0.00016927, b2 = 0.45666666;
    const double m200 = a2 * (double)tokens + b2;
    if (tokens > 4300) return m200;
    const double m10 = a1 * (double)tokens + b1;
    const double a = (m200 - m10) / 190.0;
    const double b = m200 - 200.0 * a;
    return a * (double)steps + b;
}

void shift_sigmas(const RadGeneratorDecl& d, int64_t tokens, int32_t steps, std::vector<float>* s) {
    if (d.dyn_shift) {
        const double m = (d.max_shift - d.base_shift) / (double)(d.max_seq - d.base_seq);
        const double b = d.base_shift - m * (double)d.base_seq;
        const double mu = d.shift_empirical_mu ? empirical_mu(tokens, steps)
                                               : (double)tokens * m + b;
        const float  e = d.shift_exp ? (float)std::exp(mu) : (float)mu;
        for (float& t : *s) t = e / (e + (1.0f / t - 1.0f));
    } else {
        const float sh = (float)d.shift;
        for (float& t : *s) t = sh * t / (1.0f + (sh - 1.0f) * t);
    }
}

/* diffusers' FlowMatchEulerDiscreteScheduler.set_timesteps with explicit sigmas, as the pipeline
 * calls it and at its precision: the sigmas are f32 and every shift is numpy f32 arithmetic, with
 * the Python scalars (exp(mu), the shift, the terminal) taking the array's type. */
std::vector<float> schedule(const RadGeneratorDecl& d, const std::vector<double>& fixed,
                            int32_t steps, int64_t tokens) {
    std::vector<float> s;
    if (!fixed.empty()) {
        for (double v : fixed) s.push_back((float)v);
    } else if (d.ln_std > 0.0) {
        /* Ideogram46Pipeline's _logit_normal_sigmas at _resolution_aware_mu, in f64, the sigmas
         * then f32 (the scheduler's unit shift leaves them as they are). Step i reads the
         * quantile at s = 1 - i / n: sigma = 1 - t, t = 1 - expit(mu + std ndtri(s)), clamped. */
        const int32_t n = steps > 0 ? steps : (int32_t)d.default_steps;
        const double px = (double)tokens * (double)(d.latent_scale * d.latent_scale);
        const double mu = d.ln_mu + d.ln_alpha * std::log(px / (double)d.ln_base_px);
        const double t_min = 1.0 / (1.0 + std::exp(0.5 * d.ln_logsnr_max));
        const double t_max = 1.0 / (1.0 + std::exp(0.5 * d.ln_logsnr_min));
        for (int32_t i = 0; i < n; ++i) {
            const double sk = (double)(n - i) / (double)n;
            const double y = mu + d.ln_std * ndtri(sk);
            double t = 1.0 - 1.0 / (1.0 + std::exp(-y));
            t = t < t_min ? t_min : t > t_max ? t_max : t;
            s.push_back((float)(1.0 - t));
        }
        s.push_back(0.0f);
        return s;
    } else if (d.sigma_grid > 0) {
        /* ComfyUI's `simple` scheduler: the model's table holds t = k / N for k = 1..N (an f32
         * quotient), and step i reads entry N - 1 - floor(i N / n), the floor of a Python float. */
        const int32_t n = steps > 0 ? steps : (int32_t)d.default_steps;
        const int64_t N = d.sigma_grid;
        const double ss = (double)N / (double)n;
        for (int32_t i = 0; i < n; ++i) {
            const int64_t k = N - (int64_t)((double)i * ss);
            s.push_back((float)k / (float)N);
        }
    } else {
        const int32_t n = steps > 0 ? steps : (int32_t)d.default_steps;
        /* np.linspace(1.0, 1 / n, n) in f64, then astype(f32) -- or, with `sigma_lower` > 0, the
         * schedule's own lower bound (MOSSImageScheduler: shift / (train_steps + shift - 1),
         * so the last sigma is the same for every step count). */
        const double lo = d.sigma_lower > 0.0 ? d.sigma_lower : 1.0 / (double)n;
        for (int32_t i = 0; i < n; ++i) {
            const double v = n == 1 ? 1.0 : 1.0 + (lo - 1.0) * (double)i / (double)(n - 1);
            s.push_back((float)v);
        }
    }
    if (fixed.empty()) {
        shift_sigmas(d, tokens, (int32_t)s.size(), &s);
        if (d.shift_terminal > 0 && d.shift_terminal < 1.0 && !s.empty() && s.back() < 1.0f) {
            const float scale = (1.0f - s.back()) / (float)(1.0 - d.shift_terminal);
            for (float& t : s) t = 1.0f - ((1.0f - t) / scale);
        }
    }
    s.push_back(0.0f);
    return s;
}

/* ================================================================== a discrete-time schedule */
float DiscreteTable::sigma_at(double t) const {
    const double hi = (double)(log_sigmas.size() - 1);
    t = t < 0.0 ? 0.0 : t > hi ? hi : t;
    const size_t lo = (size_t)std::floor(t), up = (size_t)std::ceil(t);
    const float w = (float)(t - std::floor(t));
    return std::exp((1.0f - w) * log_sigmas[lo] + w * log_sigmas[up]);
}

int32_t DiscreteTable::timestep(float sigma) const {
    const float l = std::log(sigma);
    int32_t best = 0;
    float bd = std::fabs(l - log_sigmas[0]);
    for (size_t i = 1; i < log_sigmas.size(); ++i) {
        const float d = std::fabs(l - log_sigmas[i]);
        if (d < bd) { bd = d; best = (int32_t)i; }
    }
    return best;
}

int discrete_table(const RadGeneratorDecl& d, DiscreteTable* out, std::string* why) {
    const int32_t n = d.train_steps;
    if (n < 2 || !(d.beta_start > 0) || !(d.beta_end > d.beta_start) || d.beta_end >= 1 ||
        (d.beta_schedule != RAD_GEN_BETAS_SCALED_LINEAR && d.beta_schedule != RAD_GEN_BETAS_LINEAR)) {
        if (why) *why = "the discrete schedule needs two or more timesteps and betas rising in (0, 1)";
        return RAD_E_INVAL;
    }
    std::vector<double> sig((size_t)n);
    double abar = 1.0;
    const bool sq = d.beta_schedule == RAD_GEN_BETAS_SCALED_LINEAR;
    const double a = sq ? std::sqrt(d.beta_start) : d.beta_start;
    const double b = sq ? std::sqrt(d.beta_end) : d.beta_end;
    for (int32_t i = 0; i < n; ++i) {
        const double v = a + (b - a) * (double)i / (double)(n - 1);
        abar *= 1.0 - (sq ? v * v : v);
        sig[(size_t)i] = std::sqrt((1.0 - abar) / abar);
    }
    if (d.zero_snr) {
        /* ComfyUI's rescale_zero_terminal_snr_sigmas: sqrt(abar) shifted to end at 0 and scaled
         * to keep its start, the last abar then set to a small positive value. */
        std::vector<double> s((size_t)n);
        for (int32_t i = 0; i < n; ++i) s[(size_t)i] = std::sqrt(1.0 / (sig[(size_t)i] * sig[(size_t)i] + 1.0));
        const double s0 = s.front(), sT = s.back();
        for (int32_t i = 0; i < n; ++i) {
            double v = (s[(size_t)i] - sT) * (s0 / (s0 - sT));
            double ab = v * v;
            if (i == n - 1) ab = 4.8973451890853435e-08;
            sig[(size_t)i] = std::sqrt((1.0 - ab) / ab);
        }
    }
    out->sigmas.resize((size_t)n);
    out->log_sigmas.resize((size_t)n);
    for (int32_t i = 0; i < n; ++i) {
        out->sigmas[(size_t)i] = (float)sig[(size_t)i];
        out->log_sigmas[(size_t)i] = (float)std::log(sig[(size_t)i]);
    }
    return RAD_OK;
}

std::vector<float> schedule_discrete(const RadGeneratorDecl& d, const DiscreteTable& t,
                                     int32_t scheduler, int32_t steps) {
    const int32_t n = steps > 0 ? steps : (int32_t)d.default_steps;
    std::vector<float> s;
    const double smin = t.sigma_min(), smax = t.sigma_max();
    /* A point i of n evenly spaced from `a` to `b`, both ends included. */
    auto lin = [](double a, double b, int32_t i, int32_t cnt) {
        return cnt <= 1 ? a : a + (b - a) * (double)i / (double)(cnt - 1);
    };
    switch (scheduler) {
    case RAD_GEN_SCHED_KARRAS: {
        const double rho = 7.0, lo = std::pow(smin, 1.0 / rho), hi = std::pow(smax, 1.0 / rho);
        for (int32_t i = 0; i < n; ++i) s.push_back((float)std::pow(lin(hi, lo, i, n), rho));
        break;
    }
    case RAD_GEN_SCHED_EXPONENTIAL:
        for (int32_t i = 0; i < n; ++i)
            s.push_back((float)std::exp(lin(std::log(smax), std::log(smin), i, n)));
        break;
    case RAD_GEN_SCHED_SIMPLE: {
        const double stride = (double)t.sigmas.size() / (double)n;
        for (int32_t i = 0; i < n; ++i)
            s.push_back(t.sigmas[t.sigmas.size() - 1 - (size_t)((double)i * stride)]);
        break;
    }
    case RAD_GEN_SCHED_BETA:
        for (int32_t k : beta_steps((int32_t)t.sigmas.size() - 1, n)) s.push_back(t.sigmas[k]);
        break;
    case RAD_GEN_SCHED_SGM_UNIFORM:
    case RAD_GEN_SCHED_NORMAL:
    default: {
        /* Timesteps from the largest sigma's to the smallest's, evenly spaced; sgm_uniform
         * spaces n + 1 and drops the last. The model's clock ends at 0. */
        const double a = (double)t.timestep(t.sigma_max()), b = (double)t.timestep(t.sigma_min());
        const bool sgm = scheduler == RAD_GEN_SCHED_SGM_UNIFORM;
        const int32_t cnt = sgm ? n + 1 : n;
        for (int32_t i = 0; i < n; ++i) s.push_back(t.sigma_at(lin(a, b, i, cnt)));
        break;
    }
    }
    s.push_back(0.0f);
    return s;
}

/* ================================================================== the beta scheduler */
namespace {
/* The regularised incomplete beta function I_x(a, b): the continued fraction (modified Lentz)
 * on the side of the mean where it converges fast. */
double inc_beta(double x, double a, double b) {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    if (x > (a + 1.0) / (a + b + 2.0)) return 1.0 - inc_beta(1.0 - x, b, a);
    const double lead = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) +
                                 a * std::log(x) + b * std::log1p(-x)) / a;
    const double tiny = 1e-300;
    double c = 1.0, d = 1.0 - (a + b) * x / (a + 1.0);
    d = 1.0 / (std::fabs(d) < tiny ? tiny : d);
    double f = d;
    for (int m = 1; m <= 300; ++m) {
        for (int odd = 0; odd < 2; ++odd) {
            const double num = odd ? -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
                                   : m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m));
            d = 1.0 + num * d;
            d = 1.0 / (std::fabs(d) < tiny ? tiny : d);
            c = 1.0 + num / c;
            if (std::fabs(c) < tiny) c = tiny;
            f *= c * d;
        }
        if (std::fabs(c * d - 1.0) < 1e-15) break;
    }
    return lead * f;
}
}  /* namespace */

double beta_ppf(double q, double a, double b) {
    if (!(q > 0.0)) return 0.0;
    if (!(q < 1.0)) return 1.0;
    double lo = 0.0, hi = 1.0;
    for (int i = 0; i < 100; ++i) {
        const double mid = 0.5 * (lo + hi);
        (inc_beta(mid, a, b) < q ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

std::vector<int32_t> beta_steps(int32_t last, int32_t steps) {
    std::vector<int32_t> ks;
    for (int32_t i = 0; i < steps; ++i) {
        const double q = 1.0 - (double)i / (double)steps;
        const int32_t k = (int32_t)std::nearbyint(beta_ppf(q, 0.6, 0.6) * (double)last);
        if (ks.empty() || ks.back() != k) ks.push_back(k);
    }
    return ks;
}

std::vector<float> schedule_beta(const RadGeneratorDecl& d, int32_t steps, int64_t tokens) {
    const int32_t n = steps > 0 ? steps : (int32_t)d.default_steps;
    const int32_t N = d.sigma_grid > 0 ? d.sigma_grid : 1000;
    std::vector<float> s;
    for (int32_t k : beta_steps(N - 1, n)) s.push_back((float)(k + 1) / (float)N);
    shift_sigmas(d, tokens, n, &s);
    s.push_back(0.0f);
    return s;
}

/* ================================================================== the flow samplers */
void er_sde_start(const RadGeneratorDecl& d, int64_t tokens, int32_t steps,
                  std::vector<float>* sigmas) {
    if (sigmas->size() < 2 || sigmas->front() < 1.0f) return;
    std::vector<float> t{ 1.0f - 1e-4f };
    shift_sigmas(d, tokens, steps, &t);
    sigmas->front() = t[0];
}

namespace {
/* ER-SDE's noise scaler, x (e^(x^0.3) + 10). */
double er_scale(double x) { return x * (std::exp(std::pow(x, 0.3)) + 10.0); }
/* sigma / alpha of a flow-matching sigma, alpha = 1 - sigma. */
double er_lambda(double s) { return s / (1.0 - s); }
}  /* namespace */

void flow_coef(int32_t sampler, const std::vector<float>& sigmas, int32_t i, float* c) {
    for (int k = 0; k < RAD_GEN_COEF_N; ++k) c[k] = 0.0f;
    const double s = sigmas[(size_t)i], sn = sigmas[(size_t)i + 1];
    if (sn == 0.0 || sampler == RAD_GEN_SAMPLER_EULER) {
        /* Euler on the clean estimate, x' = (sn / s) x + (1 - sn / s) D; D at sigma 0. */
        c[RAD_GEN_COEF_CX] = (float)(sn / s);
        c[RAD_GEN_COEF_CD] = (float)(1.0 - sn / s);
        return;
    }
    if (sampler == RAD_GEN_SAMPLER_LCM) {
        /* ComfyUI's sample_lcm: D re-noised to the next sigma with fresh noise. */
        c[RAD_GEN_COEF_CD] = (float)(1.0 - sn);
        c[RAD_GEN_COEF_CZ] = (float)sn;
        return;
    }
    /* ComfyUI's sample_er_sde on a CONST model: stage min(3, i + 1), 200 integration points,
     * s_noise 1. */
    const int stage = std::min(3, i + 1);
    const double ls = er_lambda(s), lt = er_lambda(sn);
    const double at = 1.0 - sn, r_alpha = at / (1.0 - s);
    const double r = er_scale(lt) / er_scale(ls);
    c[RAD_GEN_COEF_CX] = (float)(r_alpha * r);
    c[RAD_GEN_COEF_CD] = (float)(at * (1.0 - r));
    if (stage >= 2) {
        const double dt = lt - ls, h = -dt / 200.0;
        double s1 = 0.0, su = 0.0;
        for (int j = 0; j < 200; ++j) {
            const double p = lt + j * h, sp = er_scale(p);
            s1 += 1.0 / sp;
            su += (p - ls) / sp;
        }
        s1 *= h;
        su *= h;
        c[RAD_GEN_COEF_C1] = (float)(at * (dt + s1 * er_scale(lt)));
        c[RAD_GEN_COEF_K1] = (float)(1.0 / (ls - er_lambda(sigmas[(size_t)i - 1])));
        if (stage >= 3) {
            c[RAD_GEN_COEF_C2] = (float)(at * (dt * dt / 2.0 + su * er_scale(lt)));
            c[RAD_GEN_COEF_K2] = (float)(2.0 / (ls - er_lambda(sigmas[(size_t)i - 2])));
        }
    }
    const double v = lt * lt - ls * ls * r * r;
    c[RAD_GEN_COEF_CZ] = v > 0.0 ? (float)(at * std::sqrt(v)) : 0.0f;
}

namespace {
const char* const kSamplers[RAD_GEN_SAMPLER_COUNT] = { "euler", "euler_ancestral", "dpmpp_2m",
                                                       "lcm", "er_sde" };
const char* const kScheds[RAD_GEN_SCHED_COUNT] = { "normal", "karras", "exponential",
                                                   "sgm_uniform", "simple", "beta" };
}  /* namespace */

const char* sampler_name(int32_t id) {
    return id >= 0 && id < RAD_GEN_SAMPLER_COUNT ? kSamplers[id] : "";
}
const char* scheduler_name(int32_t id) {
    return id >= 0 && id < RAD_GEN_SCHED_COUNT ? kScheds[id] : "";
}
int32_t sampler_id(const std::string& name) {
    for (int32_t i = 0; i < RAD_GEN_SAMPLER_COUNT; ++i) if (name == kSamplers[i]) return i;
    return -1;
}
int32_t scheduler_id(const std::string& name) {
    for (int32_t i = 0; i < RAD_GEN_SCHED_COUNT; ++i) if (name == kScheds[i]) return i;
    return -1;
}

/* ================================================================== the sequence */
void image_rope(int32_t pos, int32_t h, int32_t w, int32_t* planes, int64_t n_total) {
    const int32_t h0 = -(h - h / 2), w0 = -(w - w / 2);
    int64_t k = 0;
    for (int32_t r = 0; r < h; ++r)
        for (int32_t c = 0; c < w; ++c, ++k) {
            planes[k] = pos;
            planes[n_total + k] = h0 + r;
            planes[2 * n_total + k] = w0 + c;
        }
}

void grid_rope_f(double hw_scale, float l, int32_t h, int32_t w, float* planes, int64_t n_total) {
    const float s = (float)hw_scale;
    int64_t k = 0;
    for (int32_t r = 0; r < h; ++r)
        for (int32_t c = 0; c < w; ++c, ++k) {
            planes[k] = 0.0f;
            planes[n_total + k] = s * (float)r;
            planes[2 * n_total + k] = s * (float)c;
            planes[3 * n_total + k] = l;
        }
}

void qwen_grid_rope_f(float base, int32_t h, int32_t w, float* planes, int64_t n_total) {
    int64_t k = 0;
    for (int32_t r = 0; r < h; ++r)
        for (int32_t c = 0; c < w; ++c, ++k) {
            planes[k] = base;
            planes[n_total + k] = base + (float)r;
            planes[2 * n_total + k] = base + (float)c;
            planes[3 * n_total + k] = 0.0f;
        }
}

int build_joint_layout(const Branch& b, const JointLayoutOpts& opt,
                       const std::vector<std::pair<int32_t, int32_t>>& ref_hw, Layout* out,
                       std::string* why) {
    const int32_t pad_multiple = opt.pad_multiple;
    const double hw_scale = opt.hw_scale;
    const bool text_l = opt.text_l;
    const bool grounded = opt.grounded;
    const int32_t target_h = opt.target_h;
    const int32_t target_w = opt.target_w;
    const Request::Outfill& outfill = opt.outfill;
    const int32_t rope_scheme = opt.rope_scheme;
    const double ref_t_stride = opt.ref_t_stride;
    *out = Layout{};
    const int64_t T = (int64_t)b.tokens.size();
    if (b.n_drop < 0 || b.n_drop >= T) {
        if (why) *why = "the conditioning prompt is no longer than its fixed prefix";
        return RAD_E_INVAL;
    }
    if (rope_scheme == RAD_GEN_ROPE_QWEN && (grounded || outfill.w)) {
        if (why) *why = "Qwen-VL positions place no grounded or outfilled pictures";
        return RAD_E_INVAL;
    }
    if (b.media && !grounded) {
        if (why) *why = "the joint layout reads no pictures in the prompt";
        return RAD_E_INVAL;
    }
    if (grounded && !outfill.w && (b.media ? b.media->rope.runs.size() : 0) != ref_hw.size()) {
        if (why) *why = "the prompt must ground every reference picture";
        return RAD_E_INVAL;
    }
    const int64_t text = T - b.n_drop;
    const int64_t padded = pad_multiple > 0 ? (text + pad_multiple - 1) / pad_multiple * pad_multiple
                                            : text;
    int64_t refs = 0;
    for (const auto& hw : ref_hw) refs += (int64_t)hw.first * hw.second;
    const int64_t rows = padded + refs;
    out->rows = rows;
    out->text = padded;
    out->n_pad = (int32_t)(padded - text);
    out->src.resize((size_t)rows);
    out->rope_f.assign((size_t)(4 * rows), 0.0f);
    const bool qwen = rope_scheme == RAD_GEN_ROPE_QWEN;
    for (int64_t i = 0; i < padded; ++i) {
        out->src[(size_t)i] = (int32_t)(b.n_drop + i);
        if (qwen)
            for (int cc = 0; cc < 3; ++cc) out->rope_f[(size_t)(cc * rows + i)] = (float)i;
        else if (text_l)
            out->rope_f[(size_t)(3 * rows + i)] = (float)i;
    }
    out->seg.push_back(0);
    out->bidi.push_back(0);
    int64_t row = padded, lat = 0;
    /* Qwen-VL: each picture's grid starts one past the previous one's block (its vision_start
     * token's position), the first right after the text. */
    int64_t qbase = padded;
    for (size_t k = 0; k < ref_hw.size(); ++k) {
        const int32_t h = ref_hw[k].first, w = ref_hw[k].second;
        const int64_t n = (int64_t)h * w;
        std::vector<float> pl((size_t)(4 * n));
        const bool on_t = !qwen && !grounded && ref_t_stride > 0.0;
        if (qwen) {
            qwen_grid_rope_f((float)qbase, h, w, pl.data(), n);
            qbase += 1 + std::max(h, w);
        } else {
            grid_rope_f(hw_scale, grounded || on_t ? 0.0f : -(float)(1 + k), h, w, pl.data(), n);
            if (on_t) {
                const float t = (float)(ref_t_stride * (double)(1 + k));
                for (int64_t i = 0; i < n; ++i) pl[(size_t)i] = t;
            }
        }
        if (grounded) {
            const float dy = (float)(hw_scale * (target_h - h) / 2.0);
            const float dx = (float)(hw_scale * (target_w - w) / 2.0);
            for (int64_t i = 0; i < n; ++i) {
                pl[i] = (float)(1 + k);
                pl[n + i] += dy;
                pl[2 * n + i] += dx;
                if (outfill.w) {
                    pl[n + i] = (float)(hw_scale *
                        ((outfill.y + (i / w + 0.5) * outfill.h / h) / 16.0 - 0.5));
                    pl[2 * n + i] = (float)(hw_scale *
                        ((outfill.x + (i % w + 0.5) * outfill.w / w) / 16.0 - 0.5));
                }
            }
        }
        for (int cc = 0; cc < 4; ++cc)
            std::memcpy(&out->rope_f[(size_t)(cc * rows + row)], &pl[(size_t)(cc * n)],
                        (size_t)n * sizeof(float));
        for (int64_t i = 0; i < n; ++i) out->src[(size_t)(row + i)] = (int32_t)(-(1 + lat + i));
        out->seg.push_back((int32_t)row);
        out->bidi.push_back(1);
        row += n;
        lat += n;
    }
    out->seg.push_back((int32_t)rows);
    return RAD_OK;
}

int build_layout(const Branch& b, int64_t slot_rows,
                 const std::vector<std::pair<int32_t, int32_t>>& ref_hw, Layout* out,
                 std::string* why) {
    *out = Layout{};
    const int64_t T = (int64_t)b.tokens.size();
    if (b.n_drop < 0 || b.n_drop >= T) {
        if (why) *why = "the conditioning prompt is no longer than its fixed prefix";
        return RAD_E_INVAL;
    }
    /* The media runs, in prompt order: [tok, tok + n) placeholder rows of item `item`. */
    struct Run { int64_t tok, n; int32_t item; };
    std::vector<Run> runs;
    if (b.media)
        for (const mm::RopeLayout::Run& r : b.media->rope.runs)
            runs.push_back({ r.tok, r.n, r.item });
    if (runs.size() != ref_hw.size()) {
        if (why) *why = "the prompt places " + std::to_string(runs.size()) + " picture(s) and " +
                        std::to_string(ref_hw.size()) + " were encoded for it";
        return RAD_E_INVAL;
    }
    /* Each picture's rows and where its latent rows start among all the references'. */
    std::vector<int64_t> lat0(ref_hw.size() + 1, 0);
    for (size_t i = 0; i < ref_hw.size(); ++i)
        lat0[i + 1] = lat0[i] + (int64_t)ref_hw[i].first * ref_hw[i].second;
    int64_t rows = 0;
    {
        int64_t text = T - b.n_drop;
        for (const Run& r : runs) {
            if (r.tok < b.n_drop) {
                if (why) *why = "a picture sits inside the prompt's fixed prefix";
                return RAD_E_INVAL;
            }
            text -= r.n;
        }
        rows = text;
        for (size_t i = 0; i < runs.size(); ++i) {
            const int64_t lat = (int64_t)ref_hw[i].first * ref_hw[i].second;
            if (runs[i].n * slot_rows != lat) {
                if (why) *why = "picture " + std::to_string(i + 1) + " has " +
                                std::to_string(runs[i].n) + " encoder rows, which do not tile its " +
                                std::to_string(ref_hw[i].first) + " x " +
                                std::to_string(ref_hw[i].second) + " latent grid";
                return RAD_E_INVAL;
            }
            rows += lat;
        }
    }
    out->rows = rows;
    out->src.assign((size_t)rows, 0);
    out->rope.assign((size_t)rows * 3, 0);
    out->seg.push_back(0);
    int32_t pos = 0;
    int64_t row = 0;
    size_t ri = 0;
    int64_t t = b.n_drop;
    bool in_text = false;
    auto close_text = [&]() {
        if (in_text) {
            out->seg.push_back((int32_t)row);
            out->bidi.push_back(0);
            in_text = false;
        }
    };
    while (t < T) {
        if (ri < runs.size() && t == runs[ri].tok) {
            close_text();
            const int32_t h = ref_hw[ri].first, w = ref_hw[ri].second;
            const int64_t n = (int64_t)h * w;
            for (int64_t k = 0; k < n; ++k) out->src[(size_t)(row + k)] = -(int32_t)(1 + lat0[ri] + k);
            std::vector<int32_t> pl((size_t)n * 3);
            image_rope(pos, h, w, pl.data(), n);
            for (int c = 0; c < 3; ++c)
                std::memcpy(&out->rope[(size_t)(c * rows + row)], &pl[(size_t)(c * n)],
                            (size_t)n * sizeof(int32_t));
            pos += h > w ? h : w;
            row += n;
            out->seg.push_back((int32_t)row);
            out->bidi.push_back(1);
            t += runs[ri].n;
            ++ri;
            continue;
        }
        in_text = true;
        out->src[(size_t)row] = (int32_t)t;
        for (int c = 0; c < 3; ++c) out->rope[(size_t)(c * rows + row)] = pos;
        ++pos;
        ++row;
        ++t;
    }
    close_text();
    out->next_pos = pos;
    if (row != rows) {
        if (why) *why = "the generator's sequence did not come out at the length it was sized for";
        return RAD_E_STATE;
    }
    return RAD_OK;
}

StagedMedia stage_media(const mm::PromptMedia& pm, int64_t patch_dim, uint16_t* pixels,
                        int32_t* coords, int32_t* cu, int32_t* rows) {
    StagedMedia st;
    int64_t total = 0;
    for (const mm::Placed& p : pm.items) total += p.item->n_patch;
    cu[0] = 0;
    std::vector<int32_t> tmp;
    for (const mm::Placed& p : pm.items) {
        const mm::Item& it = *p.item;
        std::memcpy(pixels + st.n_patch * patch_dim, it.pixels.data(),
                    (size_t)(it.n_patch * patch_dim) * 2);
        tmp.resize((size_t)(4 * it.n_patch));
        it.coords(0, it.n_patch, tmp.data());
        for (int cc = 0; cc < 4; ++cc)
            std::memcpy(coords + cc * total + st.n_patch, tmp.data() + cc * it.n_patch,
                        (size_t)it.n_patch * 4);
        for (int32_t s = 0; s < it.n_seg; ++s) {
            const int64_t a = it.patch_at(s), e = it.patch_at(s + 1);
            cu[st.n_seg + 1] = (int32_t)(st.n_patch + e);
            st.max_seg = std::max<int32_t>(st.max_seg, (int32_t)(e - a));
            st.seg_h.push_back(it.seg_h(s));
            st.seg_w.push_back(it.seg_w(s));
            ++st.n_seg;
        }
        st.n_patch += it.n_patch;
    }
    for (const mm::RopeLayout::Run& run : pm.rope.runs)
        for (int32_t k = 0; k < run.n; ++k) rows[st.n_rows++] = run.tok + k;
    return st;
}

}  /* namespace gen */
}  /* namespace rad */

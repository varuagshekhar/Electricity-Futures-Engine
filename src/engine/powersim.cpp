// Phase 3: C++ hot loops for the electricity price simulator.
//
// Each function mirrors a pure-Python reference in src/engine/reference.py line for line.
// Random numbers are drawn in Python and passed in, so both versions see identical inputs
// and their outputs can be compared exactly (tests/test_engine.py).
//
// Paths are independent, so the outer loop over paths runs in parallel with OpenMP.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using darr = py::array_t<double, py::array::c_style | py::array::forcecast>;
using barr = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;

// x[i,0] = innov[i,0] * init_scale ; x[i,t] = phi * x[i,t-1] + innov[i,t]
darr ar1_paths(darr innov, double phi, double init_scale) {
    if (innov.ndim() != 2) throw std::invalid_argument("innov must be 2-D (paths, steps)");
    const int n = static_cast<int>(innov.shape(0));
    const int T = static_cast<int>(innov.shape(1));
    darr out({innov.shape(0), innov.shape(1)});
    const double* in = innov.data();
    double* o = out.mutable_data();
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            const double* r = in + static_cast<size_t>(i) * T;
            double* w = o + static_cast<size_t>(i) * T;
            double prev = r[0] * init_scale;
            w[0] = prev;
            for (int t = 1; t < T; ++t) { prev = phi * prev + r[t]; w[t] = prev; }
        }
    }
    return out;
}

// Capped-state Markov chain per hour across days.
// S[i,0,h] = U[i,0,h] < pi[h] ; S[i,d,h] = S[i,d-1,h] ? U < p11[h] : U < p01[h]
barr markov_states(darr U, darr pi, darr p11, darr p01) {
    if (U.ndim() != 3) throw std::invalid_argument("U must be 3-D (paths, days, hours)");
    const int n = static_cast<int>(U.shape(0)), nd = static_cast<int>(U.shape(1)), H = static_cast<int>(U.shape(2));
    if (pi.size() != H || p11.size() != H || p01.size() != H) throw std::invalid_argument("hour vectors must match U");
    barr S({U.shape(0), U.shape(1), U.shape(2)});
    const double *u = U.data(), *ppi = pi.data(), *pp11 = p11.data(), *pp01 = p01.data();
    uint8_t* s = S.mutable_data();
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            const size_t base = static_cast<size_t>(i) * nd * H;
            for (int h = 0; h < H; ++h) s[base + h] = u[base + h] < ppi[h];
            for (int d = 1; d < nd; ++d) {
                const size_t cur = base + static_cast<size_t>(d) * H, prv = cur - H;
                for (int h = 0; h < H; ++h)
                    s[cur + h] = s[prv + h] ? (u[cur + h] < pp11[h]) : (u[cur + h] < pp01[h]);
            }
        }
    }
    return S;
}

// Mean of P(L) where P = cap if state else min(exp(L + x), upper)
static double mean_price(const double* x, const uint8_t* st, size_t N, double L, double cap, double upper) {
    double total = 0.0;
#pragma omp parallel for reduction(+ : total) schedule(static)
    for (long long k = 0; k < static_cast<long long>(N); ++k) {
        double p = (st && st[k]) ? cap : std::exp(L + x[k]);
        if (!(st && st[k]) && p > upper) p = upper;
        total += p;
    }
    return total / static_cast<double>(N);
}

// Bisection for the level L so that the mean simulated price equals target.
double solve_level(darr x, py::object states, double cap, double upper, double target,
                   double lo, double hi, int iters) {
    const size_t N = static_cast<size_t>(x.size());
    barr st_arr;
    const uint8_t* st = nullptr;
    if (!states.is_none()) {
        st_arr = states.cast<barr>();
        if (static_cast<size_t>(st_arr.size()) != N) throw std::invalid_argument("states must match x");
        st = st_arr.data();
    }
    const double* px = x.data();
    py::gil_scoped_release release;
    for (int it = 0; it < iters; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (mean_price(px, st, N, mid, cap, upper) < target) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
}

// Final prices for a solved level.
darr prices(darr x, py::object states, double L, double cap, double upper) {
    const size_t N = static_cast<size_t>(x.size());
    std::vector<py::ssize_t> shape(x.shape(), x.shape() + x.ndim());
    darr out(shape);
    barr st_arr;
    const uint8_t* st = nullptr;
    if (!states.is_none()) { st_arr = states.cast<barr>(); st = st_arr.data(); }
    const double* px = x.data();
    double* o = out.mutable_data();
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(static)
        for (long long k = 0; k < static_cast<long long>(N); ++k) {
            if (st && st[k]) { o[k] = cap; continue; }
            double p = std::exp(L + px[k]);
            o[k] = p > upper ? upper : p;
        }
    }
    return out;
}

PYBIND11_MODULE(_powersim, m) {
    m.doc() = "C++ hot loops for the India electricity price simulator";
    m.def("ar1_paths", &ar1_paths, py::arg("innov"), py::arg("phi"), py::arg("init_scale"));
    m.def("markov_states", &markov_states, py::arg("U"), py::arg("pi"), py::arg("p11"), py::arg("p01"));
    m.def("solve_level", &solve_level, py::arg("x"), py::arg("states"), py::arg("cap"), py::arg("upper"),
          py::arg("target"), py::arg("lo"), py::arg("hi"), py::arg("iters") = 40);
    m.def("prices", &prices, py::arg("x"), py::arg("states"), py::arg("L"), py::arg("cap"), py::arg("upper"));
}

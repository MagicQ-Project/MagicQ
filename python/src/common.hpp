#pragma once
// Shared pieces of the nanobind module magicq._core.
//
// Concurrency contract (also in the package docstring):
//  * Heavy native work runs with the GIL released, so other Python threads keep running.
//  * Every mutable MagicQ object (State, Density, PauliDensity, Circuit, MPS, MPO) carries an
//    access guard. Any number of computations may read one object at the same time. A method
//    that changes an object needs exclusive access. A conflicting call never blocks and never
//    races: it raises magicq.ConcurrentAccessError at once, and the object is left unchanged.
//  * Borrowed NumPy input (moments, fourth_moment) is read in place with the GIL released.
//    The caller must not write to that array until the call returns.
#include <magicq/magicq.hpp>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace magicq::python {
namespace nb = nanobind;

struct ConcurrentAccess : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Non-blocking reader/writer flag: state > 0 counts readers, -1 marks one writer.
class Guard {
  public:
    void read(const char *type) const {
        long s = state_.load(std::memory_order_acquire);
        do {
            if (s < 0)
                throw ConcurrentAccess(std::string("magicq.") + type +
                                       " is being modified by another thread");
        } while (!state_.compare_exchange_weak(s, s + 1, std::memory_order_acquire));
    }
    void end_read() const {
        state_.fetch_sub(1, std::memory_order_release);
    }
    void write(const char *type) {
        long expected = 0;
        if (!state_.compare_exchange_strong(expected, -1, std::memory_order_acquire))
            throw ConcurrentAccess(std::string("magicq.") + type +
                                   " is in use by another computation");
    }
    void end_write() {
        state_.store(0, std::memory_order_release);
    }

  private:
    mutable std::atomic<long> state_{0};
};

// A Python-owned MagicQ object with its guard. Moving creates a fresh guard and is only used
// for new objects that no other thread can see yet.
template <class T, const char *Name> struct Shared {
    static constexpr const char *name = Name;
    T value;
    Guard guard;
    explicit Shared(T v) : value(std::move(v)) {}
    Shared(Shared &&other) noexcept(std::is_nothrow_move_constructible_v<T>)
        : value(std::move(other.value)) {}
    Shared(const Shared &) = delete;
    Shared &operator=(const Shared &) = delete;
    Shared &operator=(Shared &&) = delete;
};

template <class S> class Reading {
  public:
    explicit Reading(const S &object) : object_(object) {
        object_.guard.read(S::name);
    }
    ~Reading() {
        object_.guard.end_read();
    }
    Reading(const Reading &) = delete;
    Reading &operator=(const Reading &) = delete;

  private:
    const S &object_;
};
template <class S> class Writing {
  public:
    explicit Writing(S &object) : object_(object) {
        object_.guard.write(S::name);
    }
    ~Writing() {
        object_.guard.end_write();
    }
    Writing(const Writing &) = delete;
    Writing &operator=(const Writing &) = delete;

  private:
    S &object_;
};

// Run f(value) with read access and without the GIL. The guard is taken while the GIL is
// held and released after it is retaken; neither step can block.
template <class S, class F> auto read(const S &object, F &&f) {
    Reading<S> access(object);
    nb::gil_scoped_release unlocked;
    return f(object.value);
}
template <class S, class F> auto write(S &object, F &&f) {
    Writing<S> access(object);
    nb::gil_scoped_release unlocked;
    return f(object.value);
}
// Run f() without the GIL and return its result. For native work on inputs that were already
// copied out of Python objects, such as constructors that validate or canonicalize the copy.
template <class F> auto without_gil(F &&f) {
    nb::gil_scoped_release unlocked;
    return f();
}

// Copy the value of every element of a sequence, each under its read guard. The elements stay
// referenced until all are copied: a sequence that creates its elements on access, unlike a
// list or tuple, would otherwise free them before they are read.
template <class S>
std::vector<decltype(S::value)> copy_values(nb::handle sequence, const char *message) {
    std::vector<nb::object> elements;
    for (nb::handle item : sequence) {
        if (!nb::isinstance<S>(item) || !nb::inst_ready(item))
            throw nb::type_error(message);
        elements.push_back(nb::borrow(item));
    }
    std::vector<decltype(S::value)> copies;
    copies.reserve(elements.size());
    for (const nb::object &item : elements) {
        const S &object = *nb::inst_ptr<S>(item);
        Reading<S> access(object);
        copies.push_back(object.value);
    }
    return copies;
}

inline constexpr char state_name[] = "State";
inline constexpr char density_name[] = "Density";
inline constexpr char pauli_density_name[] = "PauliDensity";
inline constexpr char circuit_name[] = "Circuit";
inline constexpr char mps_name[] = "MPS";
inline constexpr char mpo_name[] = "MPO";
using PyState = Shared<State, state_name>;
using PyDensity = Shared<Density, density_name>;
using PyPauliDensity = Shared<PauliDensity, pauli_density_name>;
using PyCircuit = Shared<Circuit, circuit_name>;
using PyMPS = Shared<MPS, mps_name>;
using PyMPO = Shared<MPO, mpo_name>;

// ---- NumPy conversion ----------------------------------------------------------------------
// Owning input: any CPU array convertible to C-contiguous complex128, copied by MagicQ.
// The copy is a byte copy, so a C-contiguous view that is not aligned for complex128 is
// still read safely.
using VectorIn = nb::ndarray<const Complex, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using MatrixIn = nb::ndarray<const Complex, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using TensorIn = nb::ndarray<const Complex, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
// Borrowed input uses the same types with .noconvert(): a NumPy complex128 array that is
// already C-contiguous and on the CPU, read in place.

inline Amplitudes copy_elements(const void *data, std::size_t count) {
    Amplitudes out(count);
    if (count)
        std::memcpy(static_cast<void *>(out.data()), data, count * sizeof(Complex));
    return out;
}
inline Amplitudes copy_vector(const VectorIn &a) {
    return copy_elements(a.data(), a.shape(0));
}
inline Amplitudes copy_square(const MatrixIn &m, const char *what) {
    if (m.shape(0) != m.shape(1))
        throw std::invalid_argument(std::string(what) + " must be a square matrix");
    return copy_elements(m.data(), m.shape(0) * m.shape(1));
}
inline Amplitudes copy_tensor(const TensorIn &t) {
    return copy_elements(t.data(), t.shape(0) * t.shape(1) * t.shape(2));
}
// Number of qubits of a square 2^n x 2^n matrix.
inline unsigned qubits_of(std::size_t dimension) {
    if (dimension == 0 || (dimension & (dimension - 1)))
        throw std::invalid_argument("matrix dimension must be a power of two");
    unsigned n = 0;
    while (dimension > 1) {
        dimension >>= 1;
        ++n;
    }
    return n;
}
inline void require_aligned(const void *data) {
    if (reinterpret_cast<std::uintptr_t>(data) % alignof(Complex) != 0)
        throw nb::type_error("borrowed array data is not aligned for complex128");
}

// A NumPy array that owns a moved C++ vector.
template <class T, class Shape>
nb::ndarray<nb::numpy, T> numpy_array(std::vector<T> values, const Shape &shape) {
    auto *storage = new std::vector<T>(std::move(values));
    nb::capsule owner(storage, [](void *p) noexcept { delete static_cast<std::vector<T> *>(p); });
    return nb::ndarray<nb::numpy, T>(storage->data(), shape.size(), shape.data(), owner);
}
inline nb::ndarray<nb::numpy, Complex> vector_array(Amplitudes values) {
    const std::vector<std::size_t> shape{values.size()};
    return numpy_array(std::move(values), shape);
}
inline nb::ndarray<nb::numpy, Complex> matrix_array(Amplitudes values, std::size_t rows) {
    const std::vector<std::size_t> shape{rows, rows ? values.size() / rows : 0};
    return numpy_array(std::move(values), shape);
}
inline std::vector<Amplitudes> copy_operators(const std::vector<MatrixIn> &operators) {
    std::vector<Amplitudes> out;
    out.reserve(operators.size());
    for (const auto &op : operators)
        out.push_back(copy_square(op, "Kraus operator"));
    return out;
}

void bind_results(nb::module_ &m);
void bind_states(nb::module_ &m);
void bind_measures(nb::module_ &m);
void bind_unit_cell(nb::module_ &m);
void bind_full_update(nb::module_ &m);
void bind_networks(nb::module_ &m);
} // namespace magicq::python

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "hnsw.hpp"

namespace py = pybind11;

template <typename T>
using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

template <typename T>
static std::vector<T> to_vector(const Array<T>& a) {
    return std::vector<T>(a.data(), a.data() + a.size());
}

template <typename T>
static py::array_t<T> to_array(const std::vector<T>& v) {
    return py::array_t<T>(py::ssize_t(v.size()), v.data());
}

// The GIL stays held in every call: search writes to a shared visited array,
// so two threads must not be inside the same graph at once.
PYBIND11_MODULE(_hnsw, m) {
    m.doc() = "HNSW graph core";
    py::class_<HnswGraph>(m, "HnswGraph")
        .def(py::init<int, int, int, bool>(), py::arg("dim"), py::arg("m"),
             py::arg("ef_construction"), py::arg("diverse") = false)
        .def("build",
             [](HnswGraph& g, const Array<float>& vectors, const Array<int32_t>& levels) {
                 if (vectors.ndim() != 2 || vectors.shape(1) != g.dim())
                     throw std::invalid_argument("vectors must have shape (n, dim)");
                 if (levels.ndim() != 1 || levels.shape(0) != vectors.shape(0))
                     throw std::invalid_argument("need one level per vector");
                 g.build(vectors.data(), levels.data(), size_t(vectors.shape(0)), [] {
                     if (PyErr_CheckSignals() != 0) throw py::error_already_set();
                 });
             })
        .def("search",
             [](HnswGraph& g, const Array<float>& query, int k, int ef) {
                 if (query.ndim() != 1 || query.shape(0) != g.dim())
                     throw std::invalid_argument("query must have shape (dim,)");
                 if (k < 1 || ef < 1) throw std::invalid_argument("k and ef must be >= 1");
                 const std::vector<Hit> hits = g.search(query.data(), k, ef);
                 py::list out(hits.size());
                 for (size_t i = 0; i < hits.size(); ++i)
                     out[i] = py::make_tuple(hits[i].id, hits[i].sim);
                 return out;
             })
        .def("restore",
             [](HnswGraph& g, const Array<float>& vectors, const Array<int32_t>& levels,
                const Array<int32_t>& links0, const Array<int32_t>& upper, int32_t enter) {
                 g.restore(to_vector(vectors), to_vector(levels), to_vector(links0),
                           to_vector(upper), enter);
             })
        .def_property_readonly("size", &HnswGraph::size)
        .def_property_readonly("enter", &HnswGraph::enter)
        .def_property_readonly("levels", [](const HnswGraph& g) { return to_array(g.levels()); })
        .def_property_readonly("upper", [](const HnswGraph& g) { return to_array(g.upper()); })
        .def_property_readonly(
            "vectors",
            [](const HnswGraph& g) {
                return to_array(g.vectors()).reshape({py::ssize_t(g.size()), py::ssize_t(g.dim())});
            })
        .def_property_readonly("links0", [](const HnswGraph& g) {
            return to_array(g.links0()).reshape({py::ssize_t(g.size()), py::ssize_t(2 * g.m())});
        });
}

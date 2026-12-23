#include "NonPlanar.hpp"
#include "Layer.hpp"
#include "Model.hpp"
#include "Print.hpp"

#include <fast_float/fast_float.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <string_view>
#include <tuple>
#include <unordered_map>

namespace Slic3r {

// ---------------------------------------------------------------------------------------------------------------------
// NonPlanarField
// ---------------------------------------------------------------------------------------------------------------------

// Bilinear interpolation of a surface with a slope limited between any two grid nodes may locally be up to 8% steeper.
static constexpr double GRID_SLOPE_MARGIN = 1.0824;

std::shared_ptr<const NonPlanarField> NonPlanarField::create(const PrintObject &object)
{
    const PrintConfig &config = object.print()->config();
    if (! config.nonplanar_enable)
        return {};
    std::vector<indexed_triangle_set> meshes;
    for (const ModelVolume *volume : object.model_object()->volumes)
        if (volume->is_model_part()) {
            indexed_triangle_set its = volume->mesh().its;
            its_transform(its, object.trafo_centered() * volume->get_matrix());
            meshes.emplace_back(std::move(its));
        }
    Params params;
    params.max_angle_deg   = config.nonplanar_max_angle;
    // The first layer is always flat.
    params.start_height    = std::max<double>(config.nonplanar_start_height, config.initial_layer_print_height);
    params.min_layer_ratio = config.nonplanar_min_layer_ratio.value * 0.01;
    // The height of the model is rarely a multiple of the layer height.
    if (! object.layers().empty())
        params.sliced_height = object.layers().back()->print_z;
    return create(meshes, params);
}

std::shared_ptr<const NonPlanarField> NonPlanarField::create(const std::vector<indexed_triangle_set> &meshes, const Params &params)
{
    BoundingBoxf3 bbox;
    for (const indexed_triangle_set &its : meshes)
        for (const stl_vertex &v : its.vertices)
            bbox.merge(v.cast<double>());
    if (! bbox.defined || bbox.max.z() < params.start_height + 0.2)
        return {};

    auto   field = std::make_shared<NonPlanarField>();
    double tangent = std::tan(std::clamp(params.max_angle_deg, 0.1, 60.) * PI / 180.);
    double slope   = tangent / GRID_SLOPE_MARGIN;
    double margin  = 5.;
    field->m_z0        = params.start_height;
    field->m_top       = bbox.max.z();
    // Not more than a layer above the model, never below it.
    field->m_sliced_top = std::max(field->m_top, std::min(params.sliced_height, field->m_top + 0.4));
    field->m_max_slope = tangent;
    field->m_cell      = params.cell;
    field->m_x0        = bbox.min.x() - margin;
    field->m_y0        = bbox.min.y() - margin;
    const int    nx    = field->m_nx = int(std::ceil((bbox.max.x() + margin - field->m_x0) / params.cell)) + 1;
    const int    ny    = field->m_ny = int(std::ceil((bbox.max.y() + margin - field->m_y0) / params.cell)) + 1;
    const double cell  = params.cell;

    // 1) Highest point of the model above every node of the grid.
    constexpr float     none = std::numeric_limits<float>::lowest();
    std::vector<float> &h    = field->m_h;
    h.assign(size_t(nx) * size_t(ny), none);
    for (const indexed_triangle_set &its : meshes)
        for (const stl_triangle_vertex_indices &tri : its.indices) {
            Vec3d a = its.vertices[tri(0)].cast<double>(), b = its.vertices[tri(1)].cast<double>(), c = its.vertices[tri(2)].cast<double>();
            for (Vec3d *p : { &a, &b, &c }) {
                p->x() = (p->x() - field->m_x0) / cell;
                p->y() = (p->y() - field->m_y0) / cell;
            }
            double area = (b.x() - a.x()) * (c.y() - a.y()) - (b.y() - a.y()) * (c.x() - a.x());
            if (std::abs(area) < 1e-9)
                continue;
            int x0 = std::max(0, int(std::ceil(std::min({ a.x(), b.x(), c.x() }) - 1e-6)));
            int x1 = std::min(nx - 1, int(std::floor(std::max({ a.x(), b.x(), c.x() }) + 1e-6)));
            int y0 = std::max(0, int(std::ceil(std::min({ a.y(), b.y(), c.y() }) - 1e-6)));
            int y1 = std::min(ny - 1, int(std::floor(std::max({ a.y(), b.y(), c.y() }) + 1e-6)));
            for (int y = y0; y <= y1; ++ y)
                for (int x = x0; x <= x1; ++ x) {
                    double u = ((b.x() - x) * (c.y() - y) - (b.y() - y) * (c.x() - x)) / area;
                    double v = ((c.x() - x) * (a.y() - y) - (c.y() - y) * (a.x() - x)) / area;
                    double w = 1. - u - v;
                    if (u < -1e-6 || v < -1e-6 || w < -1e-6)
                        continue;
                    float &node = h[size_t(y) * nx + x];
                    node = std::max(node, float(u * a.z() + v * b.z() + w * c.z()));
                }
        }

    // 2) Slope limited envelope: H(p) = max over q of top(q) - slope * |p - q|. The index of the best q is propagated
    //    over the grid by sweeps in alternating directions, the way a vector distance transform does it.
    std::vector<int>   source(h.size());
    std::vector<float> top = h;
    for (size_t i = 0; i < source.size(); ++ i)
        source[i] = top[i] == none ? -1 : int(i);
    bool changed = true;
    auto relax = [&](int x, int y, int dx, int dy) {
        int xx = x + dx, yy = y + dy;
        if (xx < 0 || yy < 0 || xx >= nx || yy >= ny)
            return;
        int src = source[size_t(yy) * nx + xx];
        if (src < 0)
            return;
        double value = top[src] - slope * cell * std::hypot(double(x - src % nx), double(y - src / nx));
        size_t i     = size_t(y) * nx + x;
        if (value > h[i] + 1e-5) {
            h[i]      = float(value);
            source[i] = src;
            changed   = true;
        }
    };
    for (int pass = 0; pass < 16 && changed; ++ pass) {
        changed = false;
        for (int y = 0; y < ny; ++ y) {
            for (int x = 0; x < nx; ++ x)
                { relax(x, y, -1, 0); relax(x, y, -1, -1); relax(x, y, 0, -1); relax(x, y, 1, -1); }
            for (int x = nx - 1; x >= 0; -- x)
                relax(x, y, 1, 0);
        }
        for (int y = ny - 1; y >= 0; -- y) {
            for (int x = nx - 1; x >= 0; -- x)
                { relax(x, y, 1, 0); relax(x, y, 1, 1); relax(x, y, 0, 1); relax(x, y, -1, 1); }
            for (int x = 0; x < nx; ++ x)
                relax(x, y, -1, 0);
        }
    }

    // 3) Do not squeeze the layers too much. A maximum of two slope limited surfaces is slope limited.
    const float lowest = float(field->m_z0 + std::clamp(params.min_layer_ratio, 0.1, 1.) * (field->m_top - field->m_z0));
    bool        flat   = true;
    for (size_t i = 0; i < h.size(); ++ i) {
        h[i] = std::clamp(h[i], lowest, float(field->m_top));
        // The surroundings of the model do not matter.
        flat &= top[i] == none || h[i] > field->m_top - 0.01;
    }
    return flat ? nullptr : field;
}

double NonPlanarField::envelope(double x, double y) const
{
    double fx = std::clamp((x - m_x0) / m_cell, 0., double(m_nx - 1));
    double fy = std::clamp((y - m_y0) / m_cell, 0., double(m_ny - 1));
    int    ix = std::min(int(fx), m_nx - 2);
    int    iy = std::min(int(fy), m_ny - 2);
    fx -= ix;
    fy -= iy;
    const float *p = m_h.data() + size_t(iy) * m_nx + ix;
    return (p[0] * (1. - fx) + p[1] * fx) * (1. - fy) + (p[m_nx] * (1. - fx) + p[m_nx + 1] * fx) * fy;
}

indexed_triangle_set NonPlanarField::straighten(const indexed_triangle_set &mesh, const Transform3d &trafo, const std::function<void()> &throw_on_cancel) const
{
    static constexpr double max_error  = 0.005;
    static constexpr double max_length = 2.;
    static constexpr double min_length = 0.25;

    std::vector<Vec3d> vertices;
    vertices.reserve(mesh.vertices.size() * 2);
    for (const stl_vertex &v : mesh.vertices)
        vertices.emplace_back(trafo * v.cast<double>());
    std::vector<stl_triangle_vertex_indices> indices = mesh.indices;
    if (trafo.linear().determinant() < 0.)
        for (stl_triangle_vertex_indices &tri : indices)
            std::swap(tri(1), tri(2));

    // The mapping is not linear, therefore long edges have to be split. The decision depends on the edge only,
    // thus both triangles sharing it are split the same way and the mesh stays watertight.
    auto needs_split = [this](const Vec3d &a, const Vec3d &b) {
        if (a.z() <= m_z0 && b.z() <= m_z0)
            return false;
        double length = (b - a).norm();
        if (length < min_length)
            return false;
        if ((b - a).head<2>().norm() > max_length)
            return true;
        double sa = this->to_sliced(a.x(), a.y(), a.z());
        double sb = this->to_sliced(b.x(), b.y(), b.z());
        for (double t : { 0.25, 0.5, 0.75 }) {
            Vec3d p = a + (b - a) * t;
            if (std::abs(this->to_sliced(p.x(), p.y(), p.z()) - (sa + (sb - sa) * t)) > max_error)
                return true;
        }
        return false;
    };

    // Longest edge bisection: a triangle is only split together with its longest edge, which keeps the triangles
    // well shaped, and avoids a cascade of slivers.
    struct Edge {
        bool split;
        int  midpoint { -1 };
    };
    std::unordered_map<uint64_t, Edge> edges;
    edges.reserve(indices.size() * 2);
    auto edge_of = [&edges, &vertices, &needs_split](int a, int b) -> Edge& {
        if (a > b)
            std::swap(a, b);
        uint64_t key = (uint64_t(uint32_t(a)) << 32) | uint32_t(b);
        auto     it  = edges.find(key);
        if (it == edges.end())
            it = edges.emplace(key, Edge { needs_split(vertices[a], vertices[b]) }).first;
        return it->second;
    };
    // Rotate the triangles so that the first edge is the longest one. Ties are resolved by the indices, the same way in both neighbors.
    auto longest_first = [&vertices](stl_triangle_vertex_indices &tri) {
        auto length = [&](int i) {
            int a = tri(i), b = tri((i + 1) % 3);
            return std::make_tuple((vertices[a] - vertices[b]).squaredNorm(), std::min(a, b), std::max(a, b));
        };
        int best = 0;
        for (int i = 1; i < 3; ++ i)
            if (length(i) > length(best))
                best = i;
        tri = stl_triangle_vertex_indices(tri(best), tri((best + 1) % 3), tri((best + 2) % 3));
    };
    for (stl_triangle_vertex_indices &tri : indices)
        longest_first(tri);

    for (;;) {
        if (throw_on_cancel)
            throw_on_cancel();
        bool any = false;
        for (bool changed = true; changed;) {
            changed = false;
            for (const stl_triangle_vertex_indices &tri : indices)
                if (edge_of(tri(0), tri(1)).split)
                    any = true;
                else if (edge_of(tri(1), tri(2)).split || edge_of(tri(2), tri(0)).split) {
                    edge_of(tri(0), tri(1)).split = true;
                    changed = any = true;
                }
        }
        if (! any)
            break;
        auto midpoint = [&vertices, &edge_of](int a, int b) {
            Edge &edge = edge_of(a, b);
            if (edge.midpoint < 0) {
                edge.midpoint = int(vertices.size());
                // Not in place, the arguments would dangle when the vector grows.
                Vec3d middle = 0.5 * (vertices[a] + vertices[b]);
                vertices.emplace_back(middle);
            }
            return edge.midpoint;
        };
        std::vector<stl_triangle_vertex_indices> next;
        next.reserve(indices.size() * 2);
        auto add = [&next, &longest_first](int a, int b, int c) {
            stl_triangle_vertex_indices tri(a, b, c);
            longest_first(tri);
            next.emplace_back(tri);
        };
        for (const stl_triangle_vertex_indices &tri : indices) {
            const int a = tri(0), b = tri(1), c = tri(2);
            if (! edge_of(a, b).split) {
                next.emplace_back(tri);
                continue;
            }
            const bool split_bc = edge_of(b, c).split, split_ca = edge_of(c, a).split;
            const int  m        = midpoint(a, b);
            if (split_ca) {
                const int q = midpoint(c, a);
                add(a, m, q);
                add(m, c, q);
            } else
                add(a, m, c);
            if (split_bc) {
                const int n = midpoint(b, c);
                add(m, b, n);
                add(m, n, c);
            } else
                add(m, b, c);
        }
        indices = std::move(next);
    }

    indexed_triangle_set out;
    out.vertices.reserve(vertices.size());
    for (const Vec3d &v : vertices)
        out.vertices.emplace_back(Vec3d(v.x(), v.y(), this->to_sliced(v.x(), v.y(), v.z())).cast<float>());
    out.indices = std::move(indices);
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// NonPlanarGCode
// ---------------------------------------------------------------------------------------------------------------------

// Locale independent fixed point formatting.
static void append_number(std::string &out, char axis, double value, int decimals)
{
    int64_t scale = 1;
    for (int i = 0; i < decimals; ++ i)
        scale *= 10;
    int64_t v = std::llround(value * double(scale));
    out += ' ';
    out += axis;
    if (v < 0) {
        out += '-';
        v = -v;
    }
    out += std::to_string(v / scale);
    if (int64_t frac = v % scale; frac != 0) {
        std::string digits = std::to_string(frac);
        out += '.';
        out.append(size_t(decimals) - digits.size(), '0');
        out += digits;
        while (out.back() == '0')
            out.pop_back();
    }
}

double NonPlanarGCode::curved_z(double x, double y, double s) const
{
    x -= m_origin.x();
    y -= m_origin.y();
    // A lifted nozzle travels at a constant distance above the layer.
    return s > m_layer_z ? m_field->to_curved(x, y, m_layer_z) + (s - m_layer_z) : m_field->to_curved(x, y, s);
}

std::string NonPlanarGCode::process_layer(const std::string &gcode)
{
    std::string out;
    out.reserve(gcode.size() * 3 / 2);
    if (! m_tagged) {
        out += "; NONPLANAR_LAYERS\n";
        m_tagged = true;
    }
    for (const char *p = gcode.data(), *end = p + gcode.size(); p < end;) {
        const char *eol = static_cast<const char*>(memchr(p, '\n', end - p));
        if (eol == nullptr) {
            this->process_line(p, end, out);
            break;
        }
        this->process_line(p, eol, out);
        p = eol + 1;
    }
    return out;
}

static bool line_starts_with(const char *p, const char *end, const char *prefix)
{
    size_t n = strlen(prefix);
    return size_t(end - p) >= n && memcmp(p, prefix, n) == 0;
}

// Commands of the timelapse blocks known not to move the printer. Anything else is assumed to do so.
static bool is_static_command(const char *p, const char *end)
{
    const char *e = p;
    while (e < end && *e != ' ' && *e != ';' && *e != '\r')
        ++ e;
    const std::string_view cmd(p, e - p);
    for (std::string_view s : { "M622", "M622.1", "M623", "M1002", "M400", "M971", "M1004", "M73", "M83", "G4" })
        if (cmd == s)
            return true;
    return false;
}

void NonPlanarGCode::process_line(const char *begin, const char *end, std::string &out)
{
    auto copy = [&]() { out.append(begin, end); out += '\n'; };
    auto forget_position = [this]() { m_xy_known = m_s_known = m_z_written_known = false; m_f_written = 0.; };

    const char *p = begin;
    while (p < end && (*p == ' ' || *p == '\t'))
        ++ p;
    if (p == end) {
        copy();
        return;
    }
    if (*p == ';') {
        double v;
        if (line_starts_with(p, end, "; SKIPPABLE_START")) {
            m_skippable       = true;
            m_skippable_moves = false;
        } else if (line_starts_with(p, end, "; SKIPPABLE_END")) {
            // A timelapse photo may be taken in the middle of an extrusion without moving the head.
            if (m_skippable && m_skippable_moves)
                forget_position();
            m_skippable = false;
        } else if (line_starts_with(p, end, "; Z_HEIGHT: ")) {
            if (fast_float::from_chars(p + 12, end, v).ec == std::errc())
                m_layer_z = v;
        } else if (line_starts_with(p, end, "; LAYER_HEIGHT: ")) {
            if (fast_float::from_chars(p + 16, end, v).ec == std::errc())
                m_layer_height = v;
        }
        copy();
        return;
    }
    if (m_skippable || *p != 'G') {
        if (m_skippable && ! is_static_command(p, end))
            m_skippable_moves = true;
        copy();
        return;
    }

    int  code = -1;
    auto res  = std::from_chars(p + 1, end, code);
    p = res.ptr;
    if (code == 91 || code == 90) {
        if (m_relative_xyz && code == 90)
            forget_position();
        m_relative_xyz = code == 91;
        copy();
        return;
    }
    if (code < 0 || code > 3 || m_relative_xyz) {
        copy();
        return;
    }

    enum { X, Y, Z, E, F, I, J, NUM };
    static const char       axes[] = "XYZEFIJ";
    std::array<double, NUM> value {};
    std::array<bool, NUM>   has {};
    const char *comment = end;
    while (p < end) {
        if (*p == ';') {
            comment = p;
            break;
        }
        const char *axis = strchr(axes, *p ++);
        if (axis == nullptr || *axis == 0)
            continue;
        double v;
        const char *num = p < end && *p == '+' ? p + 1 : p;
        if (auto r = fast_float::from_chars(num, end, v); r.ec == std::errc()) {
            value[axis - axes] = v;
            has[axis - axes]   = true;
            p = r.ptr;
        }
    }
    if (has[F])
        m_f = value[F];

    const size_t size_before = out.size();
    const bool   has_xy = has[X] || has[Y];
    if (! has_xy && ! has[Z]) {
        // Feedrate or extruder only.
        if (has[F])
            m_f_written = m_f;
        copy();
        return;
    }

    ++ m_stats.moves_in;
    const double x = has[X] ? value[X] : m_x, y = has[Y] ? value[Y] : m_y, s = has[Z] ? value[Z] : m_s;
    if (! has_xy) {
        // Vertical move, including the spiral Z hop "G2 Z.. I.. J.. P1", which is replaced by a straight one.
        m_s       = s;
        m_s_known = true;
        double z  = m_xy_known ? this->curved_z(m_x, m_y, s) : s;
        this->emit_g1(m_x, m_y, z, false, false, 0., m_f, out);
    } else if (const bool extruding = has[E] && value[E] > 0.; ! extruding && (! m_xy_known || (! m_s_known && ! has[Z]))) {
        // Coming from an unknown place. The slicer does the XY move first and moves to Z afterwards.
        // Go above the nominal top of the layer first, which is above everything that has been printed.
        if (! m_z_written_known && m_layer_z > m_field->z0())
            this->emit_g1(x, y, m_layer_z + 0.4, false, false, 0., m_max_z_speed * 60., out);
        m_x = x;
        m_y = y;
        // One axis only does not define the position.
        m_xy_known = m_xy_known || (has[X] && has[Y]);
        if (has[Z]) {
            m_s       = s;
            m_s_known = true;
        }
        if (has[Z] && m_xy_known)
            this->emit_g1(x, y, this->curved_z(x, y, s), true, has[E], value[E], m_f, out);
        else {
            if (has[F])
                m_f_written = m_f;
            copy();
        }
    } else if (code >= 2) {
        // Arc, supports are always exported with them.
        Vec2d  center(m_x + value[I], m_y + value[J]);
        Vec2d  from = Vec2d(m_x, m_y) - center, to = Vec2d(x, y) - center;
        double r  = from.norm();
        double a0 = std::atan2(from.y(), from.x()), a1 = std::atan2(to.y(), to.x());
        double da = a1 - a0;
        if (code == 3 && da <= 1e-9)
            da += 2. * PI;
        else if (code == 2 && da >= -1e-9)
            da -= 2. * PI;
        // Tolerance of 5 microns.
        double step = r > 0.01 ? 2. * std::acos(1. - std::min(1., 0.005 / r)) : PI;
        int    n    = std::max(1, int(std::ceil(std::abs(da) / step)));
        double s0   = m_s;
        for (int i = 1; i <= n; ++ i) {
            double t = double(i) / n;
            Vec2d  q = i == n ? Vec2d(x, y) : Vec2d(center + r * Vec2d(std::cos(a0 + da * t), std::sin(a0 + da * t)));
            this->emit_move(q.x(), q.y(), s0 + (s - s0) * t, has[E], value[E] / n, out);
        }
    } else
        this->emit_move(x, y, s, has[E], value[E], out);

    // Keep the comment, some of them are read by the following stages.
    if (comment != end && out.size() > size_before && out.back() == '\n') {
        out.pop_back();
        out += ' ';
        out.append(comment, end);
        out += '\n';
    }
}

void NonPlanarGCode::emit_move(double x, double y, double s, bool has_e, double e, std::string &out)
{
    struct Sample { double t, z; };
    const double x0 = m_x, y0 = m_y, s0 = m_s;
    const double length = std::hypot(x - x0, y - y0);
    const int    n      = std::max(1, int(std::ceil(length / m_field->cell())));

    std::vector<Sample> samples;
    samples.reserve(size_t(n) + 1);
    for (int i = 0; i <= n; ++ i) {
        double t = double(i) / n;
        samples.push_back({ t, this->curved_z(x0 + (x - x0) * t, y0 + (y - y0) * t, s0 + (s - s0) * t) });
    }

    // An extrusion always starts where the slicer believes to be.
    m_xy_known = m_s_known = true;
    // The first move after custom G-code: the Z of the printer is not known.
    if (! m_z_written_known || (has_e && e > 0. && std::abs(m_z_written - samples.front().z) > 0.0015))
        this->emit_g1(x0, y0, samples.front().z, false, false, 0., m_f, out);

    // Douglas-Peucker in the vertical plane of the move.
    // The number of moves matters for the preview and for the printer, a finer tolerance does not improve the surface.
    static constexpr double tolerance = 0.01;
    std::vector<int> keep { 0 };
    std::vector<std::pair<int, int>> stack { { 0, n } };
    while (! stack.empty()) {
        auto [a, b] = stack.back();
        stack.pop_back();
        int    worst = -1;
        double worst_error = tolerance;
        for (int i = a + 1; i < b; ++ i) {
            double t     = double(i - a) / (b - a);
            double error = std::abs(samples[a].z + (samples[b].z - samples[a].z) * t - samples[i].z);
            if (error > worst_error) {
                worst_error = error;
                worst       = i;
            }
        }
        if (worst < 0)
            keep.push_back(b);
        else {
            stack.emplace_back(worst, b);
            stack.emplace_back(a, worst);
        }
    }

    const double height = m_layer_height > 0. ? m_layer_height : 0.2;
    for (size_t i = 1; i < keep.size(); ++ i) {
        const Sample &a = samples[keep[i - 1]], &b = samples[keep[i]];
        double xy = (b.t - a.t) * length;
        double dz = std::abs(std::llround(b.z * 1000.) - std::llround(a.z * 1000.)) * 0.001;
        double de = e * (b.t - a.t);
        if (has_e && e > 0.) {
            // The width of the line is unchanged, its height follows the local thickness of the layer. Averaged over the move.
            double flow = 0.;
            int    num  = keep[i] - keep[i - 1];
            for (int k = keep[i - 1]; k < keep[i]; ++ k) {
                double t  = (k + 0.5) / n;
                double ss = s0 + (s - s0) * t;
                double px = x0 + (x - x0) * t - m_origin.x(), py = y0 + (y - y0) * t - m_origin.y();
                double r  = (m_field->to_curved(px, py, ss) - m_field->to_curved(px, py, ss - height)) / height;
                flow += r;
                m_stats.min_ratio = std::min(m_stats.min_ratio, r);
            }
            de *= flow / num;
        }
        double f = m_f;
        if (dz > 1e-6) {
            // Limit the vertical component of the speed.
            f = std::min(f, m_max_z_speed * 60. * std::hypot(xy, dz) / dz);
            if (s == s0 && xy > 0.05)
                m_stats.max_slope = std::max(m_stats.max_slope, dz / xy);
        }
        this->emit_g1(x0 + (x - x0) * b.t, y0 + (y - y0) * b.t, b.z, true, has_e, de, f, out);
    }
    m_x = x;
    m_y = y;
    m_s = s;
}

void NonPlanarGCode::emit_g1(double x, double y, double z, bool write_xy, bool has_e, double e, double f, std::string &out)
{
    const bool write_z = ! m_z_written_known || std::llround(z * 1000.) != std::llround(m_z_written * 1000.);
    const bool write_f = f > 0. && std::llround(f) != std::llround(m_f_written);
    if (! write_xy && ! write_z && ! has_e)
        return;
    ++ m_stats.moves_out;
    out += "G1";
    if (write_xy) {
        append_number(out, 'X', x, 3);
        append_number(out, 'Y', y, 3);
    }
    if (write_z) {
        append_number(out, 'Z', z, 3);
        m_z_written       = z;
        m_z_written_known = true;
    }
    if (has_e) {
        double wanted  = e + m_e_carry;
        double written = std::llround(wanted * 1e5) * 1e-5;
        m_e_carry = wanted - written;
        append_number(out, 'E', written, 5);
    }
    if (write_f) {
        append_number(out, 'F', double(std::llround(f)), 0);
        m_f_written = f;
    }
    out += '\n';
}

} // namespace Slic3r

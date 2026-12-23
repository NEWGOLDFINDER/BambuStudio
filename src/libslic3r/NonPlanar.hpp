#ifndef slic3r_NonPlanar_hpp_
#define slic3r_NonPlanar_hpp_

// Curved ("non-planar", conformal) layers.
//
// The model is straightened before slicing and the tool paths are bent back when the G-code is written, so that
// perimeters, infill, supports etc. are produced by the regular planar pipeline:
//
//      z_sliced = z0 + (z - z0) * (T - z0) / (H(x,y) - z0)     for z > z0, z_sliced = z below
//
// z0 is the height of the flat base, T the height of the model (rounded up to a whole layer) and H(x,y) the "envelope": the lowest surface which is
// never below the top of the model and never steeper than the maximum angle.
//  - Where the top of the model is not steeper than the maximum angle, H is the top of the model, therefore the last
//    layer follows it exactly. Elsewhere the regular stair-stepping remains.
//  - Every layer surface is at most as steep as H, hence a toolhead clearing a cone of the maximum angle
//    around the nozzle tip cannot touch what has already been printed.
//  - H <= T, therefore layers only ever get thinner than the nominal layer height, and the real Z of any point is never
//    above its sliced Z. Custom G-code which moves to an absolute, planar layer Z therefore stays above the print.

#include "libslic3r.h"
#include "Point.hpp"
#include "TriangleMesh.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace Slic3r {

class PrintObject;

class NonPlanarField
{
public:
    struct Params {
        double max_angle_deg   { 5. };
        double start_height    { 1. };
        double min_layer_ratio { 0.5 };
        double cell            { 0.25 };
        // Top of the last planar layer. The top of the model is mapped there, if it is above the top of the model.
        double sliced_height   { 0. };
    };

    // Returns nullptr if curved layers are disabled for this object, or if there is nothing to bend.
    static std::shared_ptr<const NonPlanarField> create(const PrintObject &object);
    // Meshes in object coordinates [mm], resting on Z = 0.
    static std::shared_ptr<const NonPlanarField> create(const std::vector<indexed_triangle_set> &meshes, const Params &params);

    // Height of the envelope, in object coordinates [mm].
    double envelope(double x, double y) const;
    // Local thickness of a layer relative to its nominal thickness, above the flat base.
    double ratio(double x, double y) const { return (this->envelope(x, y) - m_z0) / (m_sliced_top - m_z0); }
    double to_curved(double x, double y, double z_sliced) const
        { return z_sliced <= m_z0 ? z_sliced : m_z0 + (z_sliced - m_z0) * this->ratio(x, y); }
    double to_sliced(double x, double y, double z) const
        { return z <= m_z0 ? z : m_z0 + (z - m_z0) / this->ratio(x, y); }

    // Transform a mesh to object coordinates and straighten it.
    indexed_triangle_set straighten(const indexed_triangle_set &mesh, const Transform3d &trafo, const std::function<void()> &throw_on_cancel = {}) const;

    double z0()        const { return m_z0; }
    double top()       const { return m_top; }
    double cell()      const { return m_cell; }
    // Tangent of the maximum angle.
    double max_slope() const { return m_max_slope; }

private:
    double              m_z0 { 0. }, m_top { 0. }, m_sliced_top { 0. }, m_cell { 0.25 }, m_max_slope { 0. };
    double              m_x0 { 0. }, m_y0 { 0. };
    int                 m_nx { 0 }, m_ny { 0 };
    std::vector<float>  m_h;
};

// G-code filter, the last one of the pipeline: replaces the planar moves of a layer by curved ones.
// Every layer has to go through it in order, relative extruder distances are required.
class NonPlanarGCode
{
public:
    struct Stats {
        double max_slope { 0. };    // steepest extrusion or travel actually written, tangent
        double min_ratio { 1. };
        size_t moves_in  { 0 };
        size_t moves_out { 0 };
    };

    // origin: G-code coordinates of the object origin. max_z_speed in mm/s.
    NonPlanarGCode(std::shared_ptr<const NonPlanarField> field, const Vec2d &origin, double max_z_speed) :
        m_field(std::move(field)), m_origin(origin), m_max_z_speed(max_z_speed) {}

    std::string  process_layer(const std::string &gcode);
    const Stats& stats() const { return m_stats; }

private:
    double curved_z(double x, double y, double s) const;
    void   process_line(const char *begin, const char *end, std::string &out);
    // Bend a straight move from the current position. Coordinates are G-code coordinates with a planar (sliced) Z.
    void   emit_move(double x, double y, double s, bool has_e, double e, std::string &out);
    void   emit_g1(double x, double y, double z, bool write_xy, bool has_e, double e, double f, std::string &out);

    std::shared_ptr<const NonPlanarField> m_field;
    Vec2d   m_origin;
    double  m_max_z_speed;

    // Sliced position.
    double  m_x { 0. }, m_y { 0. }, m_s { 0. };
    // Position of the printer is not known: at the start, and after custom G-code.
    bool    m_xy_known { false }, m_s_known { false }, m_z_written_known { false };
    double  m_z_written { 0. };
    // Nominal top Z and height of the current layer.
    double  m_layer_z { 0. }, m_layer_height { 0. };
    // Feedrate requested by the slicer and feedrate the printer has been told, mm/min.
    double  m_f { 0. }, m_f_written { 0. };
    // Inside of G-code which must not be touched.
    bool    m_skippable { false }, m_relative_xyz { false };
    // The block being skipped contains something which may move the printer.
    bool    m_skippable_moves { false };
    // The tag telling the G-code viewer about curved layers has been written.
    bool    m_tagged { false };
    // Extrusion lost by rounding, carried over to the next move.
    double  m_e_carry { 0. };
    Stats   m_stats;
};

} // namespace Slic3r

#endif // slic3r_NonPlanar_hpp_

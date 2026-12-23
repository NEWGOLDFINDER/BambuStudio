#include <catch2/catch.hpp>

#include "libslic3r/NonPlanar.hpp"
#include "libslic3r/TriangleMesh.hpp"

#include <map>
#include <sstream>

using namespace Slic3r;

// 40 x 40 mm block, its top is a ridge along Y: 6 mm in the middle, 5 mm at the sides (2.86 degrees).
static indexed_triangle_set ridge()
{
    indexed_triangle_set its;
    for (float y : { -20.f, 20.f })
        for (Vec2f p : { Vec2f(-20.f, 0.f), Vec2f(20.f, 0.f), Vec2f(20.f, 5.f), Vec2f(0.f, 6.f), Vec2f(-20.f, 5.f) })
            its.vertices.emplace_back(p.x(), y, p.y());
    for (int i = 1; i < 4; ++ i) {
        its.indices.emplace_back(0, i, i + 1);
        its.indices.emplace_back(5, 5 + i + 1, 5 + i);
    }
    for (int i = 0; i < 5; ++ i) {
        int j = (i + 1) % 5;
        its.indices.emplace_back(i, i + 5, j);
        its.indices.emplace_back(j, i + 5, j + 5);
    }
    return its;
}

static NonPlanarField::Params params(double angle)
{
    NonPlanarField::Params p;
    p.max_angle_deg = angle;
    p.start_height  = 1.;
    p.sliced_height = 6.;
    return p;
}

TEST_CASE("Non-planar envelope", "[NonPlanar]")
{
    SECTION("follows a top which is not too steep") {
        auto field = NonPlanarField::create({ ridge() }, params(5.));
        REQUIRE(field);
        for (double x : { -18., -7.3, 0., 4.1, 18. })
            REQUIRE(field->envelope(x, 3.) == Approx(6. - std::abs(x) / 20.).margin(0.01));
        REQUIRE(field->to_curved(10., 0., 0.8) == Approx(0.8));
        REQUIRE(field->to_curved(10., 0., 6.) == Approx(5.5).margin(0.01));
        REQUIRE(field->to_sliced(10., 0., field->to_curved(10., 0., 4.2)) == Approx(4.2));
    }
    SECTION("is never below the model nor steeper than the limit") {
        auto field = NonPlanarField::create({ ridge() }, params(1.));
        REQUIRE(field);
        for (double x = -24.; x < 24.; x += 0.37) {
            if (std::abs(x) < 20.)
                REQUIRE(field->envelope(x, 0.) > 6. - std::abs(x) / 20. - 0.01);
            REQUIRE(std::abs(field->envelope(x + 0.3, 0.2) - field->envelope(x, 0.)) <= std::hypot(0.3, 0.2) * field->max_slope() + 1e-4);
        }
    }
    SECTION("a flat model is left alone") {
        REQUIRE(! NonPlanarField::create({ its_make_cube(10., 10., 10.) }, params(5.)));
    }
}

TEST_CASE("Non-planar straightened mesh", "[NonPlanar]")
{
    auto field = NonPlanarField::create({ ridge() }, params(5.));
    REQUIRE(field);
    indexed_triangle_set its = field->straighten(ridge(), Transform3d::Identity());
    // Watertight: every directed edge has its opposite.
    std::map<std::pair<int, int>, int> edges;
    float top = 0.f;
    for (const auto &tri : its.indices)
        for (int i = 0; i < 3; ++ i)
            ++ edges[{ tri(i), tri((i + 1) % 3) }];
    for (const auto &e : edges) {
        REQUIRE(e.second == 1);
        REQUIRE(edges.count({ e.first.second, e.first.first }) == 1);
    }
    // The ridge became a plane.
    for (const auto &v : its.vertices) {
        top = std::max(top, v.z());
        REQUIRE((v.z() < 5.97f || v.z() < 6.03f));
    }
    REQUIRE(top == Approx(6.).margin(0.03));
}

TEST_CASE("Non-planar G-code", "[NonPlanar]")
{
    auto field = NonPlanarField::create({ ridge() }, params(5.));
    REQUIRE(field);
    NonPlanarGCode filter(field, Vec2d(100., 100.), 8.);
    const std::string head = "; CHANGE_LAYER\n; Z_HEIGHT: 6\n; LAYER_HEIGHT: 0.2\nG1 X80 Y100 F12000\nG1 Z6\n";

    SECTION("a line across the ridge goes up and down") {
        std::string out = filter.process_layer(head + "G1 X120 Y100 E1 F6000\n");
        REQUIRE(out.find("X100") != std::string::npos);
        REQUIRE(out.find("Z6 E") != std::string::npos);
        REQUIRE(filter.stats().max_slope == Approx(0.05).margin(0.005));
    }
    SECTION("arcs do not survive") {
        std::string out = filter.process_layer(head + "G3 X100 Y80 I20 J0 E1\n");
        REQUIRE(out.find("G3") == std::string::npos);
        REQUIRE(out.find("X100 Y80") != std::string::npos);
    }
    SECTION("a photo in the middle of an extrusion keeps the layer curved") {
        const std::string photo = "; SKIPPABLE_START\nM622 J1\nM971 S11 C10 O0 T0\nM623\n; SKIPPABLE_END\n";
        std::string out = filter.process_layer(head + "G1 X90 Y100 E.3 F6000\n" + photo + "G1 X100 Y100 E.3\n");
        REQUIRE(out.find("Z6 E") != std::string::npos);
    }
    SECTION("after a block which moved the head the nozzle goes above the layer first") {
        const std::string block = "; SKIPPABLE_START\nG1 X0 F18000\n; SKIPPABLE_END\n";
        std::string out = filter.process_layer(head + block + "G1 X110 Y100 F12000\nG1 Z6\n");
        size_t end = out.find("SKIPPABLE_END"), up = out.find("G1 Z6.4", end), travel = out.find("G1 X110", end);
        REQUIRE(up != std::string::npos);
        REQUIRE(up < travel);
    }
}

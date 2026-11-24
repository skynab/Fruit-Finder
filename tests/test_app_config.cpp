#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>

#include "app_config.hpp"
#include "test_utils.hpp"

using namespace fruitfinder;
namespace fs = std::filesystem;

TEST(AppConfig, ShippedDefaultMatchesBuiltInDefaults) {
    AppConfig loaded;
    loaded.source = "something else";  // must be overwritten by the file
    ASSERT_TRUE(loadAppConfig(fs::path(FRUIT_SOURCE_DIR) / "config" / "default.yaml", loaded));
    const AppConfig def;
    EXPECT_EQ(loaded.source, def.source);
    EXPECT_EQ(loaded.backend, def.backend);
    EXPECT_EQ(loaded.width, def.width);
    EXPECT_DOUBLE_EQ(loaded.images_fps, def.images_fps);
    EXPECT_DOUBLE_EQ(loaded.speed, def.speed);
    EXPECT_EQ(loaded.loop, def.loop);
    EXPECT_EQ(loaded.detector, def.detector);
    EXPECT_EQ(loaded.catalog, def.catalog);
    EXPECT_EQ(loaded.eval, def.eval);
    EXPECT_EQ(loaded.track, def.track);
    EXPECT_EQ(loaded.appearance, def.appearance);
    EXPECT_EQ(loaded.mono, def.mono);
    EXPECT_EQ(loaded.record, def.record);
    EXPECT_EQ(loaded.record_dir, def.record_dir);
    EXPECT_EQ(loaded.frames, def.frames);
    EXPECT_EQ(loaded.headless, def.headless);
}

TEST(AppConfig, OnlyOverridesKeysPresent) {
    test::TempDir tmp;
    const auto path = tmp.path() / "cfg.yaml";
    std::ofstream(path) << "%YAML:1.0\n---\nsource: \"synthetic\"\nspeed: 0\nmono: 1\nappearance: 0\n";
    AppConfig cfg;
    cfg.frames = 42;
    ASSERT_TRUE(loadAppConfig(path, cfg));
    EXPECT_EQ(cfg.source, "synthetic");
    EXPECT_DOUBLE_EQ(cfg.speed, 0.0);
    EXPECT_TRUE(cfg.mono);
    EXPECT_FALSE(cfg.appearance);
    EXPECT_EQ(cfg.frames, 42);  // untouched
}

TEST(AppConfig, MissingFileFails) {
    AppConfig cfg;
    EXPECT_FALSE(loadAppConfig("no/such/config.yaml", cfg));
}

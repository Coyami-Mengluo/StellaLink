plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

val llamaVulkan=providers.gradleProperty("llamaVulkan").orNull?.toBooleanStrict() ?: true
val imageVulkan=providers.gradleProperty("imageVulkan").orNull?.toBooleanStrict() ?: true
val imageSources=rootProject.file("engine/image")
val imageObjects=layout.buildDirectory.dir("image-arm64")
val imageJni=layout.buildDirectory.dir("generated/stellaimages")
val sdkHome=android.sdkDirectory
val ndkHome=sdkHome.resolve("ndk/29.0.14206865")
val cmakeBin=sdkHome.resolve("cmake/3.31.6/bin")
val hostSuffix=if(System.getProperty("os.name").startsWith("Windows")) ".exe" else ""
val configureImages by tasks.registering(Exec::class) {
    inputs.file(imageSources.resolve("CMakeLists.txt"))
    inputs.property("imageVulkan",imageVulkan)
    outputs.file(imageObjects.map { it.file("build.ninja") })
    commandLine(cmakeBin.resolve("cmake$hostSuffix"),"-S",imageSources,"-B",imageObjects.get().asFile,
        "-G","Ninja","-DCMAKE_TOOLCHAIN_FILE="+ndkHome.resolve("build/cmake/android.toolchain.cmake").invariantSeparatorsPath,
        "-DCMAKE_MAKE_PROGRAM="+cmakeBin.resolve("ninja$hostSuffix").invariantSeparatorsPath,
        "-DANDROID_STL=c++_static","-DANDROID_ABI=arm64-v8a","-DANDROID_PLATFORM=android-29",
        "-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON","-DCMAKE_BUILD_TYPE=Release",
        "-DSTELLA_JNI_DIR="+imageJni.get().asFile.invariantSeparatorsPath,
        "-DSD_VULKAN="+if(imageVulkan)"ON" else "OFF")
}
val buildImages by tasks.registering(Exec::class) {
    dependsOn(configureImages)
    inputs.files(fileTree(imageSources) {include("android.cpp","render.h","CMakeLists.txt")})
    inputs.property("imageVulkan",imageVulkan)
    outputs.dir(imageJni)
    commandLine(cmakeBin.resolve("cmake$hostSuffix"),"--build",imageObjects.get().asFile,
        "--target","stella_image","--parallel","3")
}

val packageNotices by tasks.registering(Sync::class) {
    into(layout.buildDirectory.dir("generated/stellaAssets/licenses"))
    from(rootProject.file("LICENSE"),rootProject.file("NOTICE"))
    from(rootProject.file("engine/third_party")) { include("LICENSE.*") }
    from(android.sdkDirectory.resolve("ndk/29.0.14206865/NOTICE")) {
        rename { "NOTICE.android-ndk" }
    }
}

android {
    namespace = "io.stellalink.app"
    compileSdk = 35
    ndkVersion = "29.0.14206865"
    defaultConfig {
        applicationId = "io.stellalink.app"
        minSdk = 29
        targetSdk = 35
        versionCode = 11
        versionName = "0.9.0"
        buildConfigField("boolean","IMAGE_VULKAN",imageVulkan.toString())
        buildConfigField("boolean","LLAMA_VULKAN",llamaVulkan.toString())
        ndk { abiFilters += (providers.gradleProperty("dmxAbis").orNull ?: "arm64-v8a").split(",") }
        externalNativeBuild {
            cmake {
                arguments += listOf("-DANDROID_STL=c++_shared", "-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON")
                arguments += "-DGGML_VULKAN="+if(llamaVulkan) "ON" else "OFF"
                providers.gradleProperty("shadercSource").orNull?.let {
                    arguments += "-DGGML_VULKAN_SHADERC_SOURCE_DIR="+rootProject.file(it).invariantSeparatorsPath
                }
            }
        }
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }
    externalNativeBuild {
        cmake {
            path = file("../engine/CMakeLists.txt")
            version = "3.31.6"
        }
    }
    buildFeatures { compose = true; buildConfig = true }
    sourceSets.getByName("main").assets.srcDir(layout.buildDirectory.dir("generated/stellaAssets"))
    sourceSets.getByName("main").jniLibs.srcDir(imageJni)
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    packaging { resources.excludes += setOf("META-INF/AL2.0", "META-INF/LGPL2.1") }
}
tasks.named("preBuild") { dependsOn(packageNotices,buildImages) }
kotlin { jvmToolchain(17) }

dependencies {
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    implementation("com.squareup.okhttp3:okhttp-tls:4.12.0")
    implementation("androidx.core:core-ktx:1.13.1")
    implementation(platform("androidx.compose:compose-bom:2025.05.01"))
    implementation("androidx.activity:activity-compose:1.10.1")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-core")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.0")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.9.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")
    debugImplementation("androidx.compose.ui:ui-tooling")
    androidTestImplementation("androidx.test:core:1.7.0")
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
    androidTestImplementation("androidx.test:runner:1.7.0")
    debugImplementation("androidx.tracing:tracing:1.3.0")
}

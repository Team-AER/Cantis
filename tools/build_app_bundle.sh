#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Resolve the caller's relative path before changing to the repository.
pack_root="${CANTIS_COREAI_PACKS_DIR:-}"
if [[ -n "$pack_root" ]]; then
    pack_root="$(cd "$pack_root" && pwd)"
fi
cd "$repo_root"

configuration="${CONFIGURATION:-debug}"
swift build -c "$configuration" >&2
bin_path="$(swift build -c "$configuration" --show-bin-path)"
app_path="$bin_path/Cantis.app"
resource_bundle="$bin_path/Cantis_Cantis.bundle"
if [[ ! -d "$resource_bundle" ]]; then
    echo "Missing SwiftPM resource bundle at $resource_bundle" >&2
    exit 1
fi

staging_dir="$(mktemp -d "$bin_path/.cantis-bundle.XXXXXXXX")"
trap 'rm -rf "$staging_dir"' EXIT
staged="$staging_dir/Cantis.app"
resources="$staged/Contents/Resources"
mkdir -p "$staged/Contents/MacOS" "$resources"
cp -c "$bin_path/Cantis" "$staged/Contents/MacOS/Cantis"
cp "Cantis/Info.plist" "$staged/Contents/Info.plist"
cp -c "Cantis/Resources/AppIcon.icns" "$resources/AppIcon.icns"
tools/fetch_treble.sh
TARGET_BUILD_DIR="$staged" UNLOCALIZED_RESOURCES_FOLDER_PATH=Contents/Resources tools/fetch_treble.sh --embed
cp -cR "$resource_bundle" "$resources/Cantis_Cantis.bundle"

# Read the app target's version settings, which SwiftPM does not substitute.
swift - "$configuration" "$staged/Contents/Info.plist" <<'SWIFT'
import Foundation
let project = try NSDictionary(contentsOf: URL(fileURLWithPath: "Cantis.xcodeproj/project.pbxproj"), error: ())
let objects = project["objects"] as! [String: [String: Any]]
let target = objects.values.first { $0["isa"] as? String == "PBXNativeTarget" && $0["name"] as? String == "Cantis" }!
let configurations = objects[target["buildConfigurationList"] as! String]!["buildConfigurations"] as! [String]
let config = configurations.compactMap { objects[$0] }.first {
    ($0["name"] as? String)?.lowercased() == CommandLine.arguments[1].lowercased()
}!
let settings = config["buildSettings"] as! [String: Any]
let plist = URL(fileURLWithPath: CommandLine.arguments[2])
let info = try NSMutableDictionary(contentsOf: plist, error: ())
info["CFBundleExecutable"] = "Cantis"
info["CFBundleVersion"] = settings["CURRENT_PROJECT_VERSION"]
info["CFBundleShortVersionString"] = settings["MARKETING_VERSION"]
info.removeObject(forKey: "GlitchTipDSN")
try info.write(to: plist)
SWIFT

mlx_bundle="$bin_path/mlx-swift_Cmlx.bundle"
if [[ -s "$mlx_bundle/Contents/Resources/default.metallib" || -s "$mlx_bundle/default.metallib" ]]; then
    cp -cR "$mlx_bundle" "$resources/mlx-swift_Cmlx.bundle"
elif [[ -s "$bin_path/mlx.metallib" ]]; then
    cp -c "$bin_path/mlx.metallib" "$staged/Contents/MacOS/mlx.metallib"
elif [[ -s "$bin_path/default.metallib" ]]; then
    cp -c "$bin_path/default.metallib" "$staged/Contents/MacOS/mlx.metallib"
else
    echo "The build has no compiled MLX Metal shaders. Use an Xcode Metal-enabled build for sound training." >&2
fi

if [[ -n "$pack_root" ]]; then
    /usr/bin/python3 -B tools/coreai/pack_files.py "$pack_root" "$resources/CoreAI"
fi
plutil -lint "$staged/Contents/Info.plist" >/dev/null
if [[ -f "$resource_bundle/Contents/Info.plist" ]]; then
    codesign --force --deep --sign - "$staged"
    codesign --verify --deep --strict "$staged"
else
    # The older native SwiftPM resource accessor also searches the app root.
    cp -cR "$resource_bundle" "$staged/Cantis_Cantis.bundle"
fi

# Publish only after the whole bundle has been built and checked.
swift - "$staged" "$app_path" <<'SWIFT'
import Foundation
let source = URL(fileURLWithPath: CommandLine.arguments[1])
let destination = URL(fileURLWithPath: CommandLine.arguments[2])
if FileManager.default.fileExists(atPath: destination.path) {
    _ = try FileManager.default.replaceItemAt(destination, withItemAt: source, options: .usingNewMetadataOnly)
} else {
    try FileManager.default.moveItem(at: source, to: destination)
}
SWIFT
echo "$app_path"

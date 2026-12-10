#!/bin/zsh
# Runs the mobile UI tests in a simulator with the app's main-thread stack cut to 1 MB, the size iOS gives the
# main thread on a device (the simulator gives it 8 MB). A SwiftUI view type deep enough to overflow the runtime's
# demangler crashes here the way it does on an iPhone, instead of only on hardware.
#
#   tools/mobile_stack_check.sh ["iPhone 18 Pro Max"] [-only-testing:CantisMobileUITests/WorkspaceTests]
set -euo pipefail
cd "$(dirname "$0")/.."
device="${1:-iPhone 18 Pro Max}"
shift $(( $# > 0 ? 1 : 0 ))
# The Debug app normally keeps its code in a debug dylib, and the linker sets a stack size only on an executable.
xcodebuild test -project Cantis.xcodeproj -scheme "Cantis Mobile" -configuration Debug \
    -destination "platform=iOS Simulator,name=$device" -derivedDataPath .dd-ios \
    ENABLE_DEBUG_DYLIB=NO CANTIS_MAIN_STACK_FLAGS="-Wl,-stack_size,0x100000" "$@"

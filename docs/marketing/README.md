# Marketing kit

App Store screenshots and a demo of Cantis 1.2.0 (Sounds and iCloud sync), captured from the app's Debug demo scenes (`--ui-demo-sounds <scene> --ui-demo-render`), so they show the real interface with sample sounds and no personal data. Each App Store screenshot pairs a captured screen with a headline in the app's type: SF bold with a New York italic accent.

| File | What it is |
| --- | --- |
| `screenshots/iphone-6.9/` | Five App Store screenshots, 1320 × 2868 (6.9-inch iPhone) |
| `screenshots/ipad-13/` | Four App Store screenshots, 2064 × 2752 (13-inch iPad) |
| `app-preview-iphone-6.9.mp4` | App Store app preview, 886 × 1920, 19 seconds, H.264 with a silent stereo track |
| `sounds-iphone.jpg` | Four iPhone screens side by side, used in the main README |
| `cantis-sounds-demo.mp4` | 19-second demo: a sound arrives from the Mac and Compose renders in it |
| `app-store.md` | Promotional text, What's New, description section, keywords and TestFlight notes |

The app preview is made from the demo recording:

```bash
ffmpeg -ss 3.6 -i demo.mov -f lavfi -i anullsrc=r=44100:cl=stereo \
  -vf "fps=30,tpad=stop_mode=clone:stop_duration=4,scale=886:1920:force_original_aspect_ratio=decrease,pad=886:1920:(ow-iw)/2:(oh-ih)/2" \
  -c:v libx264 -profile:v high -level 4.0 -b:v 10M -pix_fmt yuv420p -c:a aac -b:a 128k -shortest app-preview.mp4
```

To capture again, boot the simulator, set the status bar to 9:41, grant the microphone, then launch each scene and run `xcrun simctl io <device> screenshot`. Scenes: `arrival`, `compose`, `sound`, `record`, `shelf`.

# Licenses

Kerf is licensed under the PolyForm Noncommercial License 1.0.0 (`LICENSE` at
the root; noncommercial use only).

Required Notice: Copyright (c) 2026 LIM JUN SEONG (https://github.com/imjunseong958-droid/industrial-kerf)

This folder holds the licenses and notices of what Kerf carries from elsewhere:
the fonts its text engine bundles, and what packaged releases ship beside FFmpeg.
`NOTICE` gathers their notices.

## Fonts

`crates/core/kerf-text/fonts` holds these fonts, unmodified. The text engine
embeds them with `include_bytes!`.

| Font | Author | Source | License |
|---|---|---|---|
| `Inter-Regular.ttf`, `Inter-Medium.ttf`, `Inter-SemiBold.ttf`, `Inter-Bold.ttf`, `Inter-Italic.ttf` | The Inter Project Authors | https://github.com/rsms/inter | OFL-1.1 (`OFL-Inter.txt`) |
| `NotoSerif-Regular.ttf` | The Noto Project Authors | https://github.com/notofonts/latin-greek-cyrillic | OFL-1.1 (`OFL-NotoSerif.txt`) |
| `JetBrainsMono-Regular.ttf` | The JetBrains Mono Project Authors | https://github.com/JetBrains/JetBrainsMono | OFL-1.1 (`OFL-JetBrainsMono.txt`) |

`apps/kerf-editor/assets/fonts` holds the faces the editor's own interface is set
in, unmodified, each with its license beside it (`<Font>-LICENSE.txt`). The editor
compiles them in, and every package carries the licenses in its `fonts` folder.

| Font | Author | Source | License |
|---|---|---|---|
| `Inter-Regular.ttf`, `Inter-Medium.ttf` | The Inter Project Authors | https://github.com/rsms/inter | OFL-1.1 |
| `JetBrainsMono-Regular.ttf`, `JetBrainsMono-Medium.ttf` | The JetBrains Mono Project Authors | https://github.com/JetBrains/JetBrainsMono | OFL-1.1 |
| `Pretendard-Regular.ttf`, `Pretendard-Medium.ttf` | Kil Hyung-jin | https://github.com/orioncactus/pretendard (`packages/pretendard/dist/public/static/alternative`) | OFL-1.1 |
| `IBMPlexSans-Regular.ttf`, `IBMPlexSans-Medium.ttf`, `IBMPlexSansKR-Regular.ttf`, `IBMPlexSansKR-Medium.ttf`, `IBMPlexMono-Regular.ttf`, `IBMPlexMono-Medium.ttf` | IBM Corp. | https://github.com/IBM/plex (`packages/plex-sans`, `packages/plex-sans-kr` (`ttf/hinted`), `packages/plex-mono`, each under `fonts/complete/ttf`); license in `IBMPlex-LICENSE.txt` | OFL-1.1 |
| `NotoSerif-Regular.ttf` | The Noto Project Authors | https://github.com/notofonts/latin-greek-cyrillic | OFL-1.1 |
| `NanumMyeongjo-Regular.ttf` | NHN Corporation | https://github.com/google/fonts/tree/main/ofl/nanummyeongjo | OFL-1.1 |
| `SongMyung-Regular.ttf` | The SongMyung Project Authors | https://github.com/google/fonts/tree/main/ofl/songmyung | OFL-1.1 |

## The photographs in the icon

Kerf's icon (`apps/kerf-editor/assets/icon/industrial-kerf.svg`, and the PNG, `.ico` and
`.icns` files made from it, which the editor and every package carry) holds five
photographs of Hong Kong, Tokyo and New York at night, cropped, scaled down and tinted.
Their authors dedicated each to the public domain on Wikimedia Commons (CC0 1.0), so
they come with no condition; `apps/kerf-editor/assets/icon/README.md` names each, its
author and its page.

## Footage the measurements run on

`scripts/fetch-real-footage.sh` fetches it into `target/real-footage`, outside
Git; none of it is in the repository or in what Kerf ships. It is used only by
the ignored tests named `real_footage_*`.

| Footage | Author | Source | License |
|---|---|---|---|
| *Chimera* (2014), frames 2874–2897 (3_TRAFFIC) and 3836–3837 (4_TODDLER_FOUNTAIN), DCI 4K TIFF | Netflix, Inc. | Netflix Open Content, `s3://download.opencontent.netflix.com/Chimera/tif_DCI4k2398p/` | CC BY 4.0; the script saves the license text beside the frames (`LICENSE-Chimera.txt`) |

The frames are scaled to 2048 × 1080 beside their 4K originals and otherwise
unchanged. Attribution: *Chimera*, © Netflix, Inc., licensed under the
Creative Commons Attribution 4.0 International License.

## Packaged FFmpeg (LGPLv3)

Packaged desktop releases (built by `.github/workflows/package.yml`) dynamically link a
GNU LGPL version 3 build of FFmpeg (with no `--enable-gpl` or `--enable-nonfree` components)
so users may replace the shared FFmpeg libraries with compatible modified versions per
LGPLv3 §4(d)(1). Because LGPLv3 is a supplement to GPLv3 and §4(b) requires distributing
both license texts alongside a Combined Work, `COPYING-GPLv3.txt` is kept here for the
packaging scripts to copy beside FFmpeg's `COPYING-LGPLv3.txt`. Industrial Kerf's own code
remains under the PolyForm Noncommercial License 1.0.0 (`LICENSE`).

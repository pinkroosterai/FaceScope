# FaceScope synthetic-clip assets

Source images for generating synthetic evaluation clips with code. The people are cut-outs that get composited, animated, scaled and reused over the backgrounds. The backgrounds can be panned, zoomed, animated or swapped between shots.

Measurements were taken on 2026-12-04. Face boxes come from FaceScope's own YuNet detector (`face_detection_yunet_2023mar.onnx`, score ≥ 0.6) run at native resolution. Person sprites were first composited over mid-grey and scaled to a 1280 px long side. All coordinates are in source pixels.

> **Licence status:** the `bg_*.jpg` backgrounds are CC0, public domain or CC BY-SA, with sources below. The two person sprites have an **unknown** licence: confirm it before publishing clips or anything derived from them. See [Licence obligations](#licence-obligations) and [Open issues](#open-issues).

## Summary

The generator (`tools/synth`) uses the five `bg_*.jpg` backgrounds. They are openly licensed Wikimedia Commons photos without watermarks or logos, downloaded on 2026-12-04 as Commons renderings 2048–3840 px wide. 
| File | Key | Role | Raster | Detected faces | Licence |
| --- | --- | --- | --- | --- | --- |
| `person_woman.png` | `woman` | Subject sprite | 1024×1536 RGBA | 1 (frontal) | **Unknown** |
| `person_man.png` | `man` | Subject sprite | 1024×1536 RGBA | 1 (frontal) | **Unknown** |
| `bg_office_coworking.jpg` | `office` | Clean interior, no people | 3840×2880 (4:3) | 0 | CC0 1.0 |
| `bg_party_rooftop.jpg` | `party` | Rooftop party, mid-size faces | 2048×1362 | 8 | CC BY-SA 3.0 |
| `bg_restaurant_canteen.jpg` | `restaurant` | Busy canteen, many diners | 3264×2448 (4:3) | 16 | CC BY-SA 4.0 |
| `bg_street_shibuya.jpg` | `street` | Crowd waiting at a crossing | 3840×2308 | 145 (tiny) | Public domain |
| `bg_zoo_bristol.jpg` | `zoo` | Paved plaza, zoo queue | 3840×2665 | 19 (small) | CC BY-SA 2.0 |

All backgrounds are at least as tall as a 1080-line 4:3 canvas at their default camera windows, so none needs upscaling.

## Person sprites

Both are full-length, front-facing, standing in a neutral A-pose with arms down. The camera is at eye level and the lighting is soft and even. Each sprite is 1024×1536 RGBA with a clean, anti-aliased matte: 255 distinct alpha levels, and about 1% of pixels semi-transparent along hair and edges.

**Compositing caveat:** the RGB channels under fully transparent pixels hold a bright orange-brown glow (visible when alpha is ignored, for example in `ffmpeg` previews). Always premultiply by alpha before resizing, rotating or blurring, and un-premultiply or composite with premultiplied maths afterwards. Otherwise the glow bleeds in as a halo.

Neither sprite has any articulation (no separate limbs, no profile or back views), so "animation" is limited to 2D transforms of the whole figure: translate, scale (dolly or depth), small rotation (sway), vertical bob (walk cycle), horizontal mirroring, partial occlusion, and cropping by the frame edge. The face is always frontal.

### `person_woman.png`

- Adult woman, shoulder-length wavy blonde hair, black camisole, dark grey skinny jeans, black ankle boots. Small tattoos on her arms.
- Opaque bounding box: x 301–716, y 11–1526 (figure ≈ 1516 px tall, ≈ 415 px at the widest point, arms included).
- Face box (YuNet): x 452, y 73, w 118, h 165, score 0.93. Eyes at ≈ (482, 139) and (535, 134).
- Proportions: head top ≈ y 11, eye line ≈ y 137 (≈ 8.3% of figure height from the top), face height ≈ 11% of figure height.
- Hair extends well beyond the face box. Headroom and head-protection tests should use the alpha top (y 11) as well as the detector box.

### `person_man.png`

- Adult man, short tousled grey hair, moustache and stubble, taupe crew-neck T-shirt, brown chinos, beige suede shoes.
- Opaque bounding box: x 236–764, y 10–1525 (figure ≈ 1516 px tall, ≈ 528 px at the widest point).
- Face box (YuNet): x 436, y 62, w 125, h 183, score 0.94. Eyes at ≈ (470, 135) and (530, 132).
- Proportions: head top ≈ y 10, eye line ≈ y 134 (≈ 8.2% of figure height), face height ≈ 12% of figure height.

Both figures share the same canvas, height and foot line (y ≈ 1525), so they can be placed side by side at the same scale as if they were the same distance from the camera.

## Backgrounds

Face statistics come from YuNet at native resolution and are given as heights in source pixels and vertical centres as a fraction of image height.

### `bg_office_coworking.jpg` — `office`

- Coworking space with an oak floor, white pillars, lounge seating on the left and desks on the right. Daylight. **No people, 0 faces.** This is the control background.
- 3840×2880 (4:3), so a full-height window shows the whole image. The floor fills the lower ~45%.
- Source: [Work & Wall, espace de coworking à Neyron (juillet 2021)](https://commons.wikimedia.org/wiki/File:Work_%26_Wall,_espace_de_coworking_%C3%A0_Neyron_(juillet_2021).jpg), by Benoît Prieur, 2021. **CC0 1.0** (public-domain dedication). The original is 4032×3024; this is the 3840 px Commons rendering.

### `bg_party_rooftop.jpg` — `party`

- An evening rooftop party: about 10 adults standing and talking around a buffet table, with a glass façade on the left and a city skyline under blue sky.
- **8 faces**, 59–122 px, all on one band at 0.49–0.53 of the image height. They're mid-size distractors that sit above a subject placed low in frame.
- 2048×1362 (the original resolution; it's downscaled about 0.8× at 1080 lines).
- Source: [Satisfied People At Latest Firefox Celebration Party (71201349)](https://commons.wikimedia.org/wiki/File:Satisfied_People_At_Latest_Firefox_Celebration_Party_(71201349).jpeg), by Oliver Propst, 2014, imported from 500px. **CC BY-SA 3.0**.

### `bg_restaurant_canteen.jpg` — `restaurant`

- A brightly lit canteen in Shenzhen at night. Diners sit at white tables behind rows of red stools, under a slatted ceiling with downlights.
- **16 faces**, 51–196 px, at 0.43–0.52 of the image height. Most are looking down at their food or phones, which makes them partial or low-confidence distractors.
- 3264×2448 (4:3, the original resolution). The EXIF data includes camera GPS coordinates, as on Commons.
- Source: [SZ Shenzhen Futian night restaurant interior n visitors n diner October 2018 SSG 01](https://commons.wikimedia.org/wiki/File:SZ_Shenzhen_Futian_night_restaurant_interior_n_visitors_n_diner_October_2018_SSG_01.jpg), by Mintze Wringsam, 2018. **CC BY-SA 4.0**.

### `bg_street_shibuya.jpg` — `street`

- A large crowd waiting at the Shibuya scramble crossing in front of the Tokyu building, in late-afternoon sun. A tree and a street lamp are on the left, and an empty crossing is in the foreground.
- **145 faces**, mostly 14–36 px, in a dense band at 0.68–0.74 of the image height. There are three billboard faces at about 0.6. At the default window (`view_height` 0.75) the crowd faces are about 9–22 px tall: a stress test for tiny faces.
- 3840×2308 rendering of a 5034×3026 original.
- Source: [Shibuya Crossing. Tokyo. (43460991501)](https://commons.wikimedia.org/wiki/File:Shibuya_Crossing._Tokyo._(43460991501).jpg), by Bernard Spragg (Christchurch, New Zealand), 2018. **Public domain** (dedicated by the author).

### `bg_zoo_bristol.jpg` — `zoo`

- Visitors queueing along a stone wall and a white lodge at the Bristol Zoo entrance, under trees on a summer day. The lower ~40% is an open gravel plaza, which suits figures standing on the ground.
- **19 faces**, 19–48 px, along the queue at 0.49–0.57 of the image height.
- 3840×2665 rendering of a 4703×3264 original.
- Source: [Queue for Bristol Zoo - geograph.org.uk - 6936571](https://commons.wikimedia.org/wiki/File:Queue_for_Bristol_Zoo_-_geograph.org.uk_-_6936571.jpg), by Anthony O'Neil, 2021, via Geograph Britain and Ireland. **CC BY-SA 2.0**.

### Licence obligations

- **CC0 / public domain** (`office`, `street`): no conditions.
- **CC BY-SA** (`party`, `restaurant`, `zoo`): clips that show these backgrounds are adaptations. If you share them, credit the author, the title, a link to the source and the licence, say that the image was modified (composited and reframed), and release the clip under the same or a compatible licence. Keeping the clips local, as the default `work/` output does, triggers none of this.
- CC BY-SA 2.0 and 3.0 aren't GPL-compatible. That's fine for test footage, but don't bundle those images into the package.

## Open issues

1. The origin and licence of the two **person sprites** are still unknown. They are committed to this public repository at the owner's request; confirm their licence or replace them.
2. Background faces are real and unannotated. `truth.json` covers only the composited people.

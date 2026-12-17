# Video Studio audio

Use either the ACE-Step 1.5 workflow or the MiniMax Music 3 workflow. Each creates complete songs before selecting a video excerpt. The default audition requests two 180-second candidates. Generation accepts 90–300 seconds; Music 3 may return less than its requested ceiling. Uploaded songs use their actual duration.

1. For a recording, use Director's **Upload approved source**, then **Create / import auditions**. This selects **Upload/reuse** and imports one complete candidate without running either generator. For an existing song audition, use **Import saved audition manifest**, then **Save studio changes**; or choose **Use current workflow audition** after a graph audition. Do not create another audition just to use the imported candidates. The advanced node also accepts local saved audition/audio descriptors inside ComfyUI input or output.
2. For generated songs, enter the brief and choose Instrumental, Vocal or Mixed sections. Instrumental requires no lyrics; vocal and mixed songs require the intended words. Use the same brief and exact tagged lyrics for a fair engine audition. Equal seeds across different engines do not mean equivalent songs.
3. For new songs, run **Create / import auditions** and listen to each complete matched preview. Check lyrics, musical development, artifacts and the ending, then **Choose this song**. A measured duration or signal score cannot approve musical quality. An uploaded vocal recording still needs its exact words in **Song lyrics** when requesting lyric timing.
4. Set **Excerpt start (seconds)** and **Video seconds**. The excerpt must fit the actual song, including a Music 3 candidate that ended before its requested ceiling. Video and audio share the frame/sample clock; there is no 60-second project cap. Moving the excerpt selects a different passage; it does not generate a short replacement song.
5. Choose the performance mode, prepare the soundtrack, review it, then approve it before picture generation.

In Director, use **Preview delivery mix**, listen, then choose **Approve reviewed delivery mix**. Changing a voice, sound effect or mix setting requires another preview. Listening ratings and notes are saved with each song and do not approve it automatically.

## Performance and voice

| Mode | Picture guide and timing |
|---|---|
| Natural | Full master, or the supplied full-length vocal stem, drives natural audio-led performance. |
| Dance | Full master, or the supplied full-length vocal stem, supports movement; no authored singing schedule. |
| Lyrics + lip sync | Requires lyric timing bound to this exact song and text. A supplied vocal stem can guide the performance. |
| On-screen dialogue | Requires the actual dialogue recording. The full-length guide contains that speech at its scheduled position and silence elsewhere; music remains in the final mix. |

Voice-over and SFX join the delivery mix without driving mouth movement. Dialogue is a separate input for speech visible on screen. Its **dialogue language** is independent of the song language; `auto` lets Whisper detect it, or choose an explicit supported language. Supply the exact recorded dialogue text for automatic dialogue alignment.

For supplied speech, upload **Optional on-screen dialogue**; Director selects **On-screen dialogue**. Enter **Exact recorded dialogue**, choose **Dialogue language**, and set **Dialogue starts at (seconds)** relative to the beginning of the video excerpt. Choose **Auto local alignment** under **Vocal / dialogue timing**, or upload an already reviewed report through **Verified vocal / dialogue timing**. Keep narration in **Optional off-screen voiceover** when the speaker is not meant to perform on screen. The song remains in the delivery mix; the on-screen speech guide contains the actual recording and silence outside its placement.

For singing, select **Lyrics + lip sync**. Supply a full-song **Optional isolated vocal stem**, or select **Auto local stems** under **Vocal isolation**. Select **Auto local alignment** or import a verified report, then **Preview delivery mix**. Natural and Dance modes do not require these optional analyses.

Music ducking defaults to −9 dB with an 80 ms attack and 250 ms release. Depth, attack and release control the delivery compressor; they do not change the picture guide. Effective values are recorded in the soundtrack's `ducking` report.

## Optional local analysis

**Auto local stems** uses the installed Demucs separator and caches four full-length stem files. Processing uses bounded windows. A supplied vocal stem takes precedence and must match the full canonical song clock. Automatic separation is off by default.

**Auto local alignment** uses the installed Whisper large-v3-turbo and the existing timestamp/text matching helpers. Singing also needs a supplied or automatically separated vocal stem. A supplied timing report takes precedence. Automatic results are phrase timing estimates with lexical confidence, so inspect the events before approval. Uncertain timing remains available for review alongside an unapproved delivery mix, but blocks approval and picture generation. Technical failures, including missing models or unchanged separator output, still block the preview. No automatic model downloads occur.

A new automatically aligned soundtrack must first be prepared with approval off. Approval then reuses the reviewed audio and exact timing-report hash. Changing that report invalidates approval. Ordinary dialogue remains speech; it does not become a singing instruction.

After the preview completes, expand **Review vocal / dialogue timing** beside the mix player. Compare each displayed text event and its video-relative start/end with the recording. The panel shows the saved method, text-match confidence, any recorded correction/review scope and exact report identity. An earlier preview is labelled clearly after settings change; preview the current mix before approval. This is a read-only report, not a timing editor.

For a correction, preserve the original report at the displayed path, edit a copy against the recording, upload that reviewed copy through **Verified vocal / dialogue timing**, then preview and approve again. Report sample positions use 48,000 samples per second: song events use the full-song clock, while a supplied dialogue report uses the dialogue recording's own clock before Director applies its placement. The panel has already converted the prepared events to video-relative seconds. Supplied timing and stems take precedence; clear those uploaded files to request automatic analysis instead.

There is no separate stem-player panel yet. The saved `audio_result_<attempt>.json` under `output/4d_splat/splatstage_projects/<project>/video_studio/jobs/<soundtrack-job>/` lists separated files in `stems.stems`; open those files for listening. The displayed report path and identity are text, not an original-file download action.

Strict mode checks the source/text identity, valid event ranges and confidence before picture generation. Phrase confidence measures text matching, not phoneme timing or mouth accuracy. Approving this data does not certify the resulting lip sync: play the generated take with the approved soundtrack and review its visible performance before accepting it. Full-song stem quality and full-motion singing/dialogue sync remain unqualified in the current release evidence.

## Reuse and mastering

Original native-rate audio and the canonical 48 kHz float master remain saved separately from the matched preview. Previews and the prepared delivery mix target −14 LUFS with measured true peak at or below −1 dBTP. A small final attenuation is applied when measurement exceeds that ceiling. Matching loudness does not repair an artifact inside a generated performance.

Movie output cards report the encoded file's observed loudness and true peak separately. AAC encoding can change peaks, so the approved mix's reading does not establish the encoded movie's reading. A peak advisory does not change the mix or its approval. The cards also distinguish exact presentation timing from AAC decoder padding.

Reusing a candidate avoids music generation. Changing an excerpt, voice-over or mix prepares another delivery from the saved master. Toggling approval reuses the prepared files after hash checks. Changed source or prepared files fail validation rather than silently replacing reviewed media.

Cached analysis includes bounded signal reports and native low/mid/high/onset curves for music-reactive FX. The curves are local normalized band levels; they are not vocal transcription or verified beat/downbeat timing.

The music-timing report separately stores automatically tracked beat observations and confidence. Extrapolated boundary beats are excluded. Downbeats are accent-based estimates using the supplied meter; the analyzer does not detect meter. These observations can propose cuts, which still require editing review.

## Local audition evidence

[Matched run report](C:/ComfyUI/app/output/video_studio/qualification/matched_audio_audition.md) · [Listening scorecard](C:/ComfyUI/app/output/video_studio/qualification/audio_listening_scorecard.html) · [Editable CSV](C:/ComfyUI/app/output/video_studio/qualification/audio_listening_scorecard.csv)

The measured two-candidate runs took 99.685 seconds for ACE and 407.185 seconds for Music 3. A musical winner has not been selected. Seed, native recipe, model metadata and audio hashes are recorded in the report; subsequent preview peak correction is reported separately.

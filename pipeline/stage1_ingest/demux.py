import ffmpeg
import noisereduce as nr
import soundfile as sf
from pathlib import Path
import config


class Demuxer:
    SAMPLE_RATE = 16000

    def run(self, source_path: str, work_dir: str) -> dict:
        work = Path(work_dir)
        work.mkdir(parents=True, exist_ok=True)

        source_path = self._resolve_source(source_path, work)
        video_id = Path(source_path).stem

        try:
            probe = ffmpeg.probe(source_path)
        except ffmpeg.Error as e:
            raise ValueError(f"FFmpeg cannot read file: {e.stderr.decode()}")

        duration = float(probe["format"]["duration"])
        if duration < 5:
            raise ValueError("Video too short (< 5s)")

        has_audio = any(s["codec_type"] == "audio" for s in probe["streams"])

        # Extract + denoise audio
        audio_path = None
        if has_audio:
            raw = work / f"{video_id}_raw.wav"
            audio_path = work / f"{video_id}.wav"
            try:
                (ffmpeg.input(source_path).audio
                 .output(str(raw), ar=self.SAMPLE_RATE, ac=1, acodec="pcm_s16le")
                 .overwrite_output().run(quiet=True))
            except ffmpeg.Error as e:
                raise ValueError(f"FFmpeg audio extraction failed: {e.stderr.decode()}")
            data, sr = sf.read(str(raw))
            denoised = nr.reduce_noise(y=data, sr=sr, stationary=False)
            sf.write(str(audio_path), denoised, sr)
            raw.unlink()

        # Extract frames
        frames_dir = work / f"{video_id}_frames"
        frames_dir.mkdir(exist_ok=True)

        try:
            if config.FRAME_SCENE_DETECT:
                (ffmpeg.input(source_path)
                 .filter("select", "gt(scene,0.35)")
                 .filter("scale", 1280, -1)
                 .output(str(frames_dir / "frame_%04d.jpg"), vsync="vfr", q=2)
                 .overwrite_output().run(quiet=True))
            else:
                fps = round(1 / config.FRAME_INTERVAL_SECS, 5)
                (ffmpeg.input(source_path)
                 .filter("fps", fps=fps)
                 .filter("scale", 1280, -1)
                 .output(str(frames_dir / "frame_%04d.jpg"), q=2)
                 .overwrite_output().run(quiet=True))
        except ffmpeg.Error as e:
            raise ValueError(f"FFmpeg frame extraction failed: {e.stderr.decode()}")

        frames = sorted(frames_dir.glob("*.jpg"))
        print(f"[Stage 1] video_id={video_id} duration={duration:.0f}s "
              f"frames={len(frames)} has_audio={has_audio}")

        return {
            "video_id":   video_id,
            "source_path": source_path,
            "audio_path":  str(audio_path) if audio_path else None,
            "has_audio":   has_audio,
            "frames_dir":  str(frames_dir),
            "frame_count": len(frames),
            "duration":    duration,
        }

    @staticmethod
    def _resolve_source(source_path: str, work: Path) -> str:
        """Download via yt-dlp if source_path is a URL — ffmpeg can demux a direct
        media URL but can't resolve a YouTube/Vimeo/social page URL into one, so
        every http(s) source is routed through yt-dlp first (it also handles
        direct .mp4 links fine, so there's no need to guess which case this is).
        Returns a local file path either way."""
        if not source_path.startswith(("http://", "https://")):
            return source_path

        import yt_dlp
        opts = {
            "outtmpl": str(work / "source.%(ext)s"),
            "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
            "merge_output_format": "mp4",
            "quiet": True,
            "no_warnings": True,
            # Without this, a URL that carries BOTH a video id and a playlist
            # id (e.g. a video opened from inside a playlist) makes yt-dlp
            # download the entire playlist by default — many files, none
            # matching the single "source.*" this code expects, so the
            # download silently "succeeds" while producing nothing usable.
            "noplaylist": True,
        }
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([source_path])
        except Exception as e:
            raise ValueError(f"yt-dlp could not download {source_path}: {e}")

        candidates = [p for p in work.glob("source.*") if p.suffix not in (".part", ".ytdl")]
        if not candidates:
            raise ValueError(f"yt-dlp reported success but produced no output file for {source_path}")
        downloaded = str(candidates[0])
        print(f"[Demuxer] downloaded {source_path} -> {downloaded}")
        return downloaded

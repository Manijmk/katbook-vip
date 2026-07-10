import json
import traceback
import concurrent.futures
import os
import sys
import pika

# Allow running from project root: python -m orchestrator.worker
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import config
import gpu_profile
from pipeline.stage1_ingest.demux import Demuxer
from pipeline.stage2a_audio import AudioAnalyzer
from pipeline.stage2b_visual import VisualAnalyzer
from pipeline.stage3_nlp import NLPEnricher
from pipeline.stage4_llm.client import LLMFuser
from pipeline.stage5_segmentation.segmenter import TemporalSegmenter
from pipeline.stage6_storage import StorageWriter
from orchestrator.job_state import JobState, Stage
from orchestrator.checkpoint import Checkpoint

QUEUE_IN  = "katbook.vip.ingest"
QUEUE_DLQ = "katbook.vip.dlq"
MAX_RETRIES = 3


def _load_domain():
    taxonomy_path = os.path.join(config.DOMAIN_DIR, "katbook_taxonomy.json")
    glossary_path = os.path.join(config.DOMAIN_DIR, "katbook_glossary.json")
    with open(taxonomy_path) as f:
        taxonomy = json.load(f)
    with open(glossary_path) as f:
        glossary = json.load(f).get("terms", [])
    return taxonomy, glossary


class VIPWorker:
    def __init__(self):
        taxonomy, glossary = _load_domain()
        self.demuxer   = Demuxer()
        self.audio     = AudioAnalyzer(hf_token=os.environ.get("HF_TOKEN"))
        self.visual    = VisualAnalyzer()
        self.nlp       = NLPEnricher()
        self.segmenter = TemporalSegmenter()
        self.fuser     = LLMFuser(taxonomy, glossary)
        self.storage   = StorageWriter()
        self.state     = JobState()
        print(f"[Worker] KATBOOK_ENV={config.ENV} — all components loaded")
        # All 6 GPU stages above have now loaded (or resolved to CPU), each
        # reading its config.* attribute at its own real load moment — this
        # reports what was actually picked, not a recomputation (see
        # gpu_profile._RESOLVED_LOG docstring for why that distinction matters).
        gpu_profile.log_summary()

    def process(self, job: dict) -> dict:
        video_id = job["video_id"]
        work_dir = os.path.join(config.WORK_DIR, video_id)
        os.makedirs(work_dir, exist_ok=True)
        ckpt  = Checkpoint(work_dir)
        saved = ckpt.load()

        # ── Stage 1: Ingest ────────────────────────────────────────────────
        # Always re-run: ffmpeg overwrite_output() makes this idempotent, it's
        # cheap relative to stage 2/3, and stage 2's frame/audio files live in
        # work_dir which may not have survived a crash (or a pod restart).
        self.state.set(video_id, Stage.INGEST)
        demux = self.demuxer.run(job["source_path"], work_dir)
        # demux["source_path"] is now a real local file (yt-dlp-resolved if the
        # job came in as a URL) — record it so the API's /file endpoint can
        # serve it back for playback without re-deriving anything.
        self.state.set(video_id, Stage.INGEST, {"local_path": demux["source_path"]})

        # ── Stages 2A + 2B: parallel (the expensive GPU stage) ────────────
        if "audio_res" in saved and "visual_res" in saved:
            print(f"[Worker] video_id={video_id} — resuming from checkpoint, "
                  f"skipping stage 2 (audio/visual)")
            audio_res, visual_res = saved["audio_res"], saved["visual_res"]
        else:
            self.state.set(video_id, Stage.AUDIO)
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                audio_fut  = ex.submit(self.audio.run, demux) if demux["has_audio"] else None
                visual_fut = ex.submit(self.visual.run, demux["frames_dir"], demux["duration"])
                audio_res  = audio_fut.result() if audio_fut else {}
                visual_res = visual_fut.result()
            ckpt.save(audio_res=audio_res, visual_res=visual_res)

        # ── Stage 3: NLP + Stage 5: Segmentation (BEFORE LLM) ─────────────
        if "nlp_res" in saved and "segments" in saved:
            print(f"[Worker] video_id={video_id} — resuming from checkpoint, "
                  f"skipping stage 3/5 (nlp/segmentation)")
            nlp_res  = saved["nlp_res"]
            segments = saved["segments"]
            language = saved.get("language", "en")
        else:
            self.state.set(video_id, Stage.NLP)
            transcript      = audio_res.get("transcript", [])
            transcript_text = " ".join(s["text"] for s in transcript)
            language        = audio_res.get("language", "en")
            nlp_res = self.nlp.run(transcript_text, visual_res, transcript=transcript,
                                   language=language)

            self.state.set(video_id, Stage.SEGMENTATION)
            segments = self.segmenter.segment(
                nlp_res["embedded_windows"],
                audio_res.get("speakers", []),
                self.visual.change_events(visual_res),
            )
            if not segments:
                segments = [{"start": 0.0, "end": demux["duration"]}]
            ckpt.save(nlp_res=nlp_res, segments=segments, language=language)

        # ── Stage 4: LLM tag per segment + Stage 6: Store ─────────────────
        self.state.set(video_id, Stage.LLM)
        transcript      = audio_res.get("transcript", [])
        done_indices    = set(saved.get("completed_segment_indices", []))
        segment_outputs = dict(saved.get("segment_outputs", {}))
        output = []

        for i, seg in enumerate(segments):
            if i in done_indices:
                output.append(segment_outputs[str(i)])
                continue

            seg_transcript = [w for w in transcript
                              if seg["start"] <= w["start"] <= seg["end"]]
            seg_frames     = [f for f in visual_res
                              if seg["start"] <= f["timestamp"] <= seg["end"]]
            seg_text       = " ".join(s["text"] for s in seg_transcript)
            # Embed THIS segment's own text directly — nlp_res["segment_embeddings"]
            # is indexed by fixed-size ~30s window, not by final segment (see
            # SegmentEmbedder.embed()'s docstring), so reusing it here was storing
            # semantically mismatched vectors in Qdrant for most segments.
            seg_emb        = self.nlp.embedder.embed(seg_text)

            tag = self.fuser.tag_segment(seg_text, nlp_res, seg_frames)

            self.state.set(video_id, Stage.STORAGE)
            self.storage.write(
                video_id, i, seg["start"], seg["end"],
                seg_text, tag.model_dump(), seg_emb, tag.confidence,
                language=language
            )
            entry = {**seg, "index": i, "tag": tag.model_dump()}
            output.append(entry)
            done_indices.add(i)
            segment_outputs[str(i)] = entry
            ckpt.save(completed_segment_indices=sorted(done_indices),
                     segment_outputs=segment_outputs)
            print(f"[Worker] segment {i+1}/{len(segments)} "
                  f"topic={tag.topic!r} conf={tag.confidence:.2f}")

        self.state.done(video_id, len(output))
        ckpt.clear()
        return {"video_id": video_id, "segments": output}

    def _on_message(self, ch, method, props, body):
        job   = json.loads(body)
        retry = (props.headers or {}).get("x-retry-count", 0)
        print(f"[Worker] received job video_id={job.get('video_id')} retry={retry}")
        try:
            result = self.process(job)
            ch.basic_ack(method.delivery_tag)
            print(f"[Worker] done video_id={result['video_id']} "
                  f"segments={len(result['segments'])}")
        except Exception:
            traceback.print_exc()
            self.state.failed(job.get("video_id", "?"), traceback.format_exc())
            # basic_nack(requeue=True) redelivers the ORIGINAL message unchanged —
            # headers can't be mutated that way, so x-retry-count never actually
            # incremented and MAX_RETRIES never tripped (KAVES gap analysis §3.5:
            # the DLQ existed but nothing could ever route a message into it).
            # Ack the original and explicitly republish instead, so the retry
            # count is real.
            ch.basic_ack(method.delivery_tag)
            if retry < MAX_RETRIES:
                ch.basic_publish(
                    exchange="", routing_key=QUEUE_IN, body=body,
                    properties=pika.BasicProperties(
                        delivery_mode=2, headers={"x-retry-count": retry + 1}),
                )
            else:
                print(f"[Worker] video_id={job.get('video_id')} exhausted "
                      f"{MAX_RETRIES} retries — routing to {QUEUE_DLQ}")
                ch.basic_publish(
                    exchange="", routing_key=QUEUE_DLQ, body=body,
                    properties=pika.BasicProperties(
                        delivery_mode=2, headers={"x-retry-count": retry,
                                                  "x-last-error": traceback.format_exc()[-2000:]}),
                )

    def start(self):
        # heartbeat=0 disables AMQP heartbeats — required because _on_message
        # blocks the connection for the full pipeline duration (whisper +
        # visual + NLP + one LLM call per segment, easily minutes on CPU).
        # BlockingConnection only sends/processes heartbeats between calls, so
        # a long callback starves them; without this, RabbitMQ decides the
        # connection is dead mid-job and drops it — the job itself finishes
        # fine, but the final basic_ack() then hits a closed channel and
        # crashes the whole worker (seen in practice: "topic=... conf=1.00"
        # logged immediately before ChannelWrongStateError).
        params = pika.URLParameters(config.RMQ_URL)
        params.heartbeat = 0
        conn = pika.BlockingConnection(params)
        ch   = conn.channel()
        # QUEUE_IN and QUEUE_DLQ are declared plainly and DLQ routing is handled
        # explicitly in _on_message above — no x-dead-letter-exchange argument.
        # (The old version pointed x-dead-letter-exchange at QUEUE_DLQ, but that
        # argument names an EXCHANGE, not a queue; no such exchange existed, so
        # RabbitMQ silently dropped every dead-lettered message instead of
        # routing it anywhere.)
        ch.queue_declare(queue=QUEUE_IN, durable=True)
        ch.queue_declare(queue=QUEUE_DLQ, durable=True)
        ch.basic_qos(prefetch_count=1)
        ch.basic_consume(QUEUE_IN, self._on_message)
        print(f"[Worker] waiting for jobs on {QUEUE_IN} ...")
        ch.start_consuming()


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    VIPWorker().start()

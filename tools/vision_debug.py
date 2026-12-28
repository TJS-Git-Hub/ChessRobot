"""One hardware-free visual entry for image, video or camera diagnostics.

Never constructs a robot. Images are single observations, not repeated-frame
stability evidence. Videos and cameras use the same production Gen4 adapter.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.dont_write_bytecode=True
from recognition.image_output import save_images
from localization.live_vision import CameraFrame,LatestCamera,HandCheck,LatestHands,observe_board
from localization.onnx_vision_adapter import ONNXVisionAdapter
from localization.offset_measurement import VisionCalibration,CenterMeasurer
from localization.camera_geometry import ImageGeometry
from recognition.onnx_pipeline.chess_recognizer import ChessRecognizer
from tools.vision_live import render,load_font,PreviewAnchors,PreviewLabels


def serializable(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)


def save(directory,prefix,raw,result,canonical=None,overlay=None):
    directory.mkdir(parents=True,exist_ok=True)
    attachments = {}
    images = {}
    for suffix,pixels in (('raw',raw),('canonical',canonical),('preview',overlay)):
        path = directory / f'{prefix}_{suffix}.png'
        attachments[suffix] = path.name if pixels is not None else None
        if pixels is None:
            if not path.exists():
                continue
            # A reused output directory must not show a previous observation.
            pixels = np.zeros((80, 400, 3), dtype=np.uint8)
            cv2.putText(pixels, 'No current ' + suffix + ' image', (15,45), 0, .7, (200,200,200), 2)
        images[path] = pixels
    payload = dict(result, attachments=attachments)
    if not save_images(images, (directory / f'{prefix}.json', payload), default=serializable):
        raise OSError(f'Diagnostic snapshot could not be saved: {prefix}')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--image',type=Path)
    modes.add_argument('--video',type=Path)
    modes.add_argument('--camera',type=int,default=None)
    parser.add_argument('--hand-model',type=Path)
    parser.add_argument('--calibration',type=Path)
    parser.add_argument('--output-dir',type=Path,default=Path.home()/'.codex/cache/tasks/chessrobot-debug'/datetime.now().strftime('%Y%m%d_%H%M%S'))
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--max-seconds',type=float,default=0)
    args=parser.parse_args(argv)
    output=args.output_dir.resolve()
    if output.is_relative_to(ROOT):parser.error('Output directory must be outside the project')
    if args.camera is None and args.video is None and args.image is None:args.camera=2
    if args.camera is not None and args.hand_model is None:parser.error('Live camera requires --hand-model')
    if args.image is not None and not args.image.is_file():parser.error('Image missing')
    if args.video is not None and not args.video.is_file():parser.error('Video missing')
    cv2.setNumThreads(4)
    calibration=VisionCalibration.load(args.calibration) if args.calibration else VisionCalibration.from_config()
    recognizer=ChessRecognizer()
    if recognizer.pose_session is None or recognizer.classifier_session is None:raise RuntimeError('Required ONNX model missing')
    if args.image:
        raw=cv2.imread(str(args.image))
        if raw is None:raise ValueError('Image decode failed')
        raw=ImageGeometry(calibration).apply(raw)
        result=observe_board(recognizer,raw)
        result.update(source_kind='single_image',stable=False,control_ready=False,
                      note='Single image does not establish temporal stability',frame_id=1,captured_at=None)
        canonical=None
        if result['matrix'] is not None:
            canonical=cv2.warpPerspective(raw,np.asarray(result['matrix']),(450,500))
            if not result['rejection']:
                result['piece_offsets']=CenterMeasurer(calibration).measure(canonical,result['grid_chars'])
        save(output,'image',raw,result,canonical)
        print(json.dumps(dict(output=str(output),rejection=result['rejection'],stable=False,control_ready=False)))
        return 2 if result['rejection'] else 0
    adapter=ONNXVisionAdapter(recognizer,calibration=calibration,headless=True,
                             measure_all=True,require_hand_check=args.camera is not None,allow_control=False)
    camera=hands=video=None;fonts=None;anchors=PreviewAnchors();labels=PreviewLabels();show_offsets=True
    output.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();last_save=-1.;frame_id=0;last_frame=-1;last_event=None
    def retire_observation(state, reason):
        nonlocal last_event, last_save
        anchors.clear()
        labels.clear()
        last_event = None
        last_save = -1.  # Publish the next observation even within this second.
        save(output, 'latest', None, dict(state=state, reason=reason,
             source_kind='camera' if camera else 'video', frame_id=None,
             control_ready=False, snapshot=None))
        if not args.headless:
            waiting = np.zeros((180, 640, 3), dtype=np.uint8)
            cv2.putText(waiting, reason, (15,90), 0, .7, (0,200,200), 2)
            cv2.imshow('ChessRobot Visual Diagnostics - NO ROBOT', waiting)

    def reset_observation():
        adapter.reset_baseline()
        retire_observation('SETTLING', 'Reconfirming committed board')

    if not args.headless:fonts=(load_font(22),load_font(17),load_font(14))
    try:
        if args.camera is not None:
            camera=LatestCamera(args.camera,1920,1080).start()
            hands=LatestHands(camera,HandCheck(args.hand_model)).start()
        else:
            video=cv2.VideoCapture(str(args.video))
            if not video.isOpened():raise RuntimeError('Video cannot open')
        last_progress = time.monotonic()
        stalled = False
        with (output/'events.jsonl').open('w',encoding='utf8') as log:
            while not args.max_seconds or time.monotonic()-start<args.max_seconds:
                if camera:
                    error = camera.error or hands.error
                    packet = None if error else camera.read()
                    now = time.monotonic()
                    fresh = (packet is not None and packet.frame_id > last_frame
                             and 0 <= now - packet.captured_at <= .60)
                    if not fresh:
                        elapsed = now - last_progress
                        expired = packet is not None and not 0 <= now - packet.captured_at <= .60
                        if not stalled and (error or expired or elapsed > .60):
                            adapter.process_packet(None)
                            retire_observation(adapter.gate.state, error or 'Waiting for camera frame')
                            stalled = True
                        elif not stalled and packet is not None and packet.frame_id == last_frame:
                            # The adapter rechecks late hand evidence on duplicates without voting.
                            previous_state = adapter.gate.state
                            adapter.process_packet(packet, hand_record=hands.read())
                            if adapter.gate.state == 'OCCLUDED_OR_MOVING' and previous_state != adapter.gate.state:
                                retire_observation(adapter.gate.state, adapter.gate.reason)
                                stalled = True
                        if error or elapsed > (2 if last_frame >= 0 else 10):
                            raise RuntimeError(error or 'Camera stream lost')
                        if not args.headless:
                            key = cv2.waitKey(1) & 255
                            if key in (27, ord('q')):
                                break
                            if key == ord('r'):
                                reset_observation()
                                stalled = True
                        time.sleep(.005)
                        continue
                    last_progress = now
                    stalled = False
                    view=camera
                else:
                    ok,raw=video.read()
                    if not ok:break
                    frame_id+=1;packet=CameraFrame(frame_id,time.monotonic(),raw)
                    view=SimpleNamespace(actual_size=(raw.shape[1],raw.shape[0]),capture_fps=video.get(cv2.CAP_PROP_FPS),preview_fps=0)
                last_frame=packet.frame_id
                hand_record = hands.read() if hands else None
                previous_state = adapter.gate.state
                event=adapter.process_packet(packet,hand_record=hand_record)
                if camera and adapter.gate.state == 'OCCLUDED_OR_MOVING' and previous_state != adapter.gate.state:
                    # A fresh frame can also revoke the previous snapshot between periodic saves.
                    retire_observation(adapter.gate.state, adapter.gate.reason)
                if adapter.error:raise RuntimeError(adapter.error)
                if event is not None:
                    last_event=event.move_str
                    log.write(json.dumps(dict(kind='move_proposal',event_id=event.event_id,move=last_event),ensure_ascii=False)+'\n');log.flush()
                snapshot=adapter.get_snapshot()
                canonical=None;overlay=None
                reset = False
                if snapshot is not None:
                    snapshot['source_kind']='camera' if camera else 'video'
                    snapshot['control_ready']=False
                    exact=adapter.last_published_packet
                    if exact is not None and exact.frame_id==snapshot['frame_id']:
                        canonical=cv2.warpPerspective(exact.image,np.asarray(snapshot['matrix']),(450,500))
                if not args.headless:
                    frame=adapter.image_geometry.apply(packet.image)
                    overlay=render(frame,adapter.gate,view,fonts,last_event or '仅视觉观察，无动作',show_offsets,
                        hand_record.count if hand_record else 0,adapter.motion.transform,anchors,True,labels,{},unified=True)
                    cv2.imshow('ChessRobot Visual Diagnostics - NO ROBOT',overlay)
                    key=cv2.waitKey(1)&255
                    if key in (27,ord('q')):break
                    if key == ord('r'):
                        reset_observation()
                        stalled = True
                        reset = True  # Never save pre-reset images or a stale snapshot below.
                    if key==ord('o'):show_offsets=not show_offsets
                    if key==ord('s'):
                        save(output,datetime.now().strftime('%Y%m%d_%H%M%S_%f'),packet.image,
                             dict(state=adapter.gate.state,reason=adapter.gate.reason,frame_id=packet.frame_id,snapshot=snapshot),canonical,overlay)
                if not reset and time.monotonic()-last_save>=1:
                    save(output,'latest',packet.image,dict(state=adapter.gate.state,reason=adapter.gate.reason,
                         source_kind='camera' if camera else 'video',frame_id=packet.frame_id,control_ready=False,snapshot=snapshot),canonical,overlay)
                    last_save=time.monotonic()
                if video:
                    fps=video.get(cv2.CAP_PROP_FPS)
                    time.sleep(1/min(max(fps,1),60))
    finally:
        adapter.close()
        if hands:hands.close()
        if camera:camera.close()
        if video:video.release()
        if not args.headless:cv2.destroyAllWindows()
    return 0


if __name__=='__main__':raise SystemExit(main())

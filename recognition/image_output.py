"""Checked image publication shared by collection and observation tools."""
import json
import os
from pathlib import Path
import tempfile

import cv2


def save_images(images, metadata=None, *, default=None):
    """Stage all files beside their targets. Publish the JSON record last."""
    pending = []
    complete = False
    published = []
    backups = []
    try:
        for dest, pixels in images.items():
            dest = Path(dest)
            with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".", suffix="_" + dest.name, delete=False) as f:
                temp = Path(f.name)
            pending.append((temp, dest))
            if not cv2.imwrite(str(temp), pixels) or not temp.stat().st_size:
                raise OSError(f"Image write failed: {dest.name}")
        if metadata is not None:
            dest, data = metadata
            with tempfile.NamedTemporaryFile(dir=dest.parent, mode="w", encoding="utf-8", delete=False) as f:
                pending.append((Path(f.name), dest))
                json.dump(data, f, ensure_ascii=False, indent=2, default=default)
        for temp, dest in pending:
            if dest.exists():
                # Keep prior evidence recoverable until the whole group is live.
                backup = temp.with_name(temp.name + ".previous")
                os.replace(dest, backup)
                backups.append((backup, dest))
            os.replace(temp, dest)
            published.append(dest)
        complete = True
        return True
    except (OSError, cv2.error, TypeError, ValueError) as exc:
        for dest in reversed(published):
            dest.unlink(missing_ok=True)
        for backup, dest in reversed(backups):
            os.replace(backup, dest)
        print(f"Save failed: {exc}")
        return False
    finally:
        if complete:
            for backup, _ in backups:
                backup.unlink(missing_ok=True)
        for temp, _ in pending:
            temp.unlink(missing_ok=True)

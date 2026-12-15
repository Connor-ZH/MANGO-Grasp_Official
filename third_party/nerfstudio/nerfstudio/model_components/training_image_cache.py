"""Bounded reuse of unchanged training images after the model's own preprocessing."""
from collections import OrderedDict
import weakref

import torch


class TrainingImageCache:
    """Cache pure preprocessing without autograd graphs; track sources weakly.

    Keep a full set only when it fits. Otherwise retain the current image so
    metrics and losses can share preprocessing without thrashing a partial set.
    Resolution/device changes, in-place edits and new tensor objects invalidate
    entries. Evaluation can bypass this cache without evicting training images.
    """

    def __init__(self, max_bytes):
        self.max_bytes = max_bytes
        self.context = None
        self.entries = OrderedDict()
        self.nbytes = 0

    def get(self, image, downscale, device, num_images, prepare):
        if (image.requires_grad or torch.is_inference_mode_enabled()
                or torch.is_inference(image) or self.max_bytes <= 0
                or torch.is_autocast_enabled(image.device.type)):
            return prepare(image)
        context = (downscale, torch.device(device), image.device, image.dtype, tuple(image.shape), num_images)
        if context != self.context:
            self.entries.clear()
            self.nbytes = 0
            self.context = context
        key = id(image)
        entry = self.entries.get(key)
        if entry is not None:
            source, version, value, value_version = entry
            if source() is image and version == image._version and value_version == value._version:
                self.entries.move_to_end(key)
                return value
            self.nbytes -= value.numel() * value.element_size()
            del self.entries[key]
        value = prepare(image)
        size = value.numel() * value.element_size()
        if size > self.max_bytes:
            return value
        if size * max(1, num_images) > self.max_bytes:
            self.entries.clear()
            self.nbytes = 0
        while self.entries and self.nbytes + size > self.max_bytes:
            _, old = self.entries.popitem(last=False)
            self.nbytes -= old[2].numel() * old[2].element_size()
        self.entries[key] = (weakref.ref(image), image._version, value, value._version)
        self.nbytes += size
        return value

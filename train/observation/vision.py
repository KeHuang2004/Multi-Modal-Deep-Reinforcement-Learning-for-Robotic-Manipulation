from typing import Any, Dict

import numpy as np


class EyeInHandRGBDObservation:
	"""Extract and normalize eye-in-hand RGBD observation as (4, H, W)."""

	def __init__(self, height: int = 128, width: int = 128):
		self.height = int(height)
		self.width = int(width)

	def extract(self, raw_obs: Any) -> np.ndarray:
		if not isinstance(raw_obs, dict):
			return np.zeros((4, self.height, self.width), dtype=np.float32)

		rgb = self._find_rgb(raw_obs)
		depth = self._find_depth(raw_obs)

		if rgb is None:
			rgb = np.zeros((self.height, self.width, 3), dtype=np.float32)
		else:
			rgb = self._to_float_rgb(rgb)
			rgb = self._resize_nearest(rgb, self.height, self.width)

		if depth is None:
			depth = np.zeros((self.height, self.width), dtype=np.float32)
		else:
			depth = self._to_float_depth(depth)
			depth = self._resize_nearest(depth, self.height, self.width)
			depth = np.nan_to_num(depth, nan=0.0, posinf=1.0, neginf=0.0)
			d_min = float(np.min(depth))
			d_max = float(np.max(depth))
			if d_max > d_min:
				depth = (depth - d_min) / (d_max - d_min)
			else:
				depth = np.zeros_like(depth, dtype=np.float32)

		rgb_chw = np.transpose(rgb, (2, 0, 1))
		depth_chw = depth[None, ...]
		rgbd = np.concatenate([rgb_chw, depth_chw], axis=0)
		return rgbd.astype(np.float32)

	def _find_rgb(self, raw_obs: Dict[str, Any]):
		priority_keys = [
			"robot0_eye_in_hand_image",
			"robot0_eye_in_hand_rgb",
			"eye_in_hand_image",
			"eye_in_hand_rgb",
		]
		for key in priority_keys:
			if key in raw_obs:
				return raw_obs[key]

		for key, val in raw_obs.items():
			k = key.lower()
			if "eye" in k and "hand" in k and "image" in k:
				return val
			if "eye" in k and "hand" in k and "rgb" in k:
				return val
		return None

	def _find_depth(self, raw_obs: Dict[str, Any]):
		priority_keys = [
			"robot0_eye_in_hand_depth",
			"eye_in_hand_depth",
		]
		for key in priority_keys:
			if key in raw_obs:
				return raw_obs[key]

		for key, val in raw_obs.items():
			k = key.lower()
			if "eye" in k and "hand" in k and "depth" in k:
				return val
		return None

	def _to_float_rgb(self, rgb: Any) -> np.ndarray:
		rgb = np.asarray(rgb)
		if rgb.ndim == 4 and rgb.shape[0] == 1:
			rgb = rgb[0]
		if rgb.ndim == 3 and rgb.shape[0] in (1, 3, 4) and rgb.shape[-1] not in (1, 3, 4):
			rgb = np.transpose(rgb, (1, 2, 0))
		if rgb.ndim == 2:
			rgb = np.stack([rgb, rgb, rgb], axis=-1)
		if rgb.ndim == 3 and rgb.shape[-1] == 1:
			rgb = np.repeat(rgb, 3, axis=-1)
		if rgb.ndim == 3 and rgb.shape[-1] > 3:
			rgb = rgb[..., :3]
		if rgb.ndim != 3:
			raise ValueError(f"Unsupported rgb shape: {rgb.shape}")
		rgb = rgb.astype(np.float32)
		if float(np.max(rgb)) > 1.0:
			rgb = rgb / 255.0
		rgb = np.clip(rgb, 0.0, 1.0)
		return rgb

	def _to_float_depth(self, depth: Any) -> np.ndarray:
		depth = np.asarray(depth, dtype=np.float32)
		if depth.ndim == 4 and depth.shape[0] == 1:
			depth = depth[0]
		if depth.ndim == 3:
			if depth.shape[-1] == 1:
				depth = depth[..., 0]
			elif depth.shape[0] == 1:
				depth = depth[0]
			else:
				# Fallback for unexpected 3-channel depth-like arrays.
				depth = depth[..., 0]
		if depth.ndim != 2:
			raise ValueError(f"Unsupported depth shape: {depth.shape}")
		return depth

	def _resize_nearest(self, arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
		arr = np.asarray(arr)
		if arr.ndim == 2:
			in_h, in_w = arr.shape
			if in_h == out_h and in_w == out_w:
				return arr.astype(np.float32)
			y_idx = np.linspace(0, max(in_h - 1, 0), out_h).astype(np.int32)
			x_idx = np.linspace(0, max(in_w - 1, 0), out_w).astype(np.int32)
			return arr[np.ix_(y_idx, x_idx)].astype(np.float32)

		if arr.ndim == 3:
			in_h, in_w, c = arr.shape
			if in_h == out_h and in_w == out_w:
				return arr.astype(np.float32)
			y_idx = np.linspace(0, max(in_h - 1, 0), out_h).astype(np.int32)
			x_idx = np.linspace(0, max(in_w - 1, 0), out_w).astype(np.int32)
			out = arr[np.ix_(y_idx, x_idx, np.arange(c))]
			return out.astype(np.float32)

		raise ValueError(f"Unsupported array rank for resize: {arr.ndim}")



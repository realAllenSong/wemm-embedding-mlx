"""WeMM-Embedding-Omni on Apple silicon (MLX): text, image and video-frame embeddings in one space."""
__version__ = "0.1.0"

from .model import WeMMEmbedding
from .preprocess import Preprocessor, video_frames

__all__ = ["WeMMEmbedding", "Preprocessor", "video_frames", "__version__"]

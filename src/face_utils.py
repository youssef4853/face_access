import numpy as np
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

mtcnn = MTCNN(image_size=160, margin=14, keep_all=False, device=device)
resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)


def _fallback(img):
    """No face detected: resize the full image and normalize like MTCNN does."""
    arr = np.asarray(img.resize((160, 160)), dtype=np.float32)
    arr = (arr - 127.5) / 128.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def face_tensor(img):
    """img: PIL RGB image. Returns (tensor 3x160x160, face_was_detected)."""
    face = mtcnn(img)
    if face is not None:
        return face, True
    return _fallback(img), False


@torch.no_grad()
def embed(tensors):
    """List of 3x160x160 tensors -> L2-normalized embeddings (N x 512)."""
    batch = torch.stack(tensors).to(device)
    emb = resnet(batch)
    emb = torch.nn.functional.normalize(emb, p=2, dim=1)
    return emb.cpu().numpy()

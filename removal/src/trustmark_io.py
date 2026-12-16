"""Petites fonctions autour de TrustMark : charger le modèle, lire les bits, comparer au message attendu."""
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from trustmark import TrustMark


def load_trustmark(model_type="Q", device=""):
    """Charge TrustMark (télécharge les poids au premier lancement)."""
    return TrustMark(verbose=False, model_type=model_type, device=device)


def expected_bits(tm, message, mode="binary"):
    """Les 100 bits que l'encodeur a cachés pour ce message (données + ECC + version)."""
    if mode == "binary":
        return tm.ecc.encode_binary([message])[0].astype(np.uint8)
    return tm.ecc.encode_text([message])[0].astype(np.uint8)


@torch.no_grad()
def raw_bits(tm, image):
    """Les 100 bits bruts lus par le décodeur, AVANT correction d'erreurs.
    On refait le même pré-traitement que TrustMark.decode()."""
    img = tm.get_the_image_for_processing(image.convert("RGB"))
    img = img.resize((tm.model_resolution_dec, tm.model_resolution_dec), Image.BILINEAR)
    x = transforms.ToTensor()(img).unsqueeze(0).to(tm.decoder.device) * 2.0 - 1.0
    return (tm.decoder.decoder(x) > 0).cpu().numpy()[0].astype(np.uint8)


def decode(tm, image, mode="binary"):
    """Décodage officiel (avec ECC) : renvoie (message, détecté)."""
    msg, detected, _ = tm.decode(image.convert("RGB"), MODE=mode)
    return msg, bool(detected)


def bit_accuracy(bits_a, bits_b):
    return float(np.mean(np.asarray(bits_a) == np.asarray(bits_b)))


def evaluate(tm, image, message, mode="binary"):
    """Tout ce qu'il faut savoir sur une image : bits bruts, décodage officiel, message correct ou non."""
    exp = expected_bits(tm, message, mode)
    got = raw_bits(tm, image)
    msg, detected = decode(tm, image, mode)
    return {
        "bit_accuracy": bit_accuracy(exp, got),     # sur les 100 bits bruts
        "detected": detected,                       # le décodeur dit « il y a une marque »
        "message_ok": detected and msg == message,  # il relit exactement le bon message
        "decoded": msg,
    }

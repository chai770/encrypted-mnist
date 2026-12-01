import tenseal as ts 
import torch
from torchvision import datasets, transforms
from train import DigitMLP
import sys

def evaluate_encrypted(x, model):
    hidden = x.matmul(model.hidden.weight.detach().T.tolist())
    hidden = hidden + model.hidden.bias.detach().tolist()
    hidden = hidden * hidden

    logits = hidden.matmul(model.output.weight.detach().T.tolist())
    return logits + model.output.bias.detach().tolist()


def main():
    model = DigitMLP("square")
    model.load_state_dict(torch.load("checkpoints/square.pt", weights_only = True))
    model.eval()

    test_data = datasets.MNIST(
        "data", train = False, transform = transforms.ToTensor()
    )
    image, label = test_data[0]

    # Distorting the image 
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    image = image * scale
    print(f"Pixel intensity scale: {scale:g}")

    with torch.no_grad():
        plaintext_logits = model(image.unsqueeze(0)).squeeze(0)

    # Client creates the keys and encrypts the pixels.
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree = 8192,
        coeff_mod_bit_sizes = [50, 35, 35, 35, 50],
    )
    context.global_scale = 2**35
    context.generate_galois_keys()

    secret_key = context.secret_key()
    encrypted_image = ts.ckks_vector(context, image.flatten().tolist())

    # The evaluator receives the ciphertext with a public context.
    context.make_context_public()
    encrypted_logits = evaluate_encrypted(encrypted_image, model)

    # The client decrypts the ten digit scores.
    decrypted_logits = torch.tensor(
        encrypted_logits.decrypt(secret_key), dtype = torch.float64
    )
    max_error = (plaintext_logits - decrypted_logits).abs().max().item()
    top_two = plaintext_logits.topk(2).values
    margin = (top_two[0] - top_two[1]).item()
    print(f"Plaintext top-two margin: {margin:.3f}")

    print(f"True label:            {label}")
    print(f"PyTorch prediction:    {plaintext_logits.argmax().item()}")
    print(f"CKKS prediction:       {decrypted_logits.argmax().item()}")
    print(f"Max logit difference:  {max_error:.3e}")
    print()
    print("Digit     PyTorch        CKKS")
    for digit in range(10):
        print(f"{digit:>5} {plaintext_logits[digit]:>11.6f} {decrypted_logits[digit]:>11.6f}")


if __name__ == "__main__":
    main()
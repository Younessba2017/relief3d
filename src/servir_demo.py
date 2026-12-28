"""Ouvrir la démonstration hors ligne, sur la boucle locale uniquement."""
import socket
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


DEMO = Path(__file__).resolve().parents[1] / "demo"


class ServeurLocal(ThreadingHTTPServer):
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def ouvrir_serveur(port=8000):
    handler = partial(SimpleHTTPRequestHandler, directory=str(DEMO))
    try:
        return ServeurLocal(("127.0.0.1", port), handler)
    except OSError:
        # Si le port est pris, laisser le système en attribuer un autre.
        return ServeurLocal(("127.0.0.1", 0), handler)


def main():
    if not (DEMO / "index.html").is_file():
        raise SystemExit("Impossible de trouver demo/index.html.")
    with ouvrir_serveur() as serveur:
        adresse = f"http://localhost:{serveur.server_port}/"
        print(f"Relief3D  |  {adresse}", flush=True)
        print("Gardez cette fenetre ouverte pendant la demonstration.")
        print("Pour arreter le serveur, appuyez sur Ctrl+C.")
        try:
            webbrowser.open(adresse)
            serveur.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

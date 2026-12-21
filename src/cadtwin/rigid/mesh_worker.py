import os
import pickle
import sys
import time


def main() -> None:
    replies = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    requests = sys.stdin.buffer

    from . import geometry

    faces: dict[str, list] = {}

    def send(message: tuple) -> None:
        pickle.dump(message, replies)
        replies.flush()

    while True:
        try:
            request = pickle.load(requests)
        except EOFError:
            return
        try:
            kind = request[0]
            if kind == "part":
                for message in geometry.mesh_part(*request[1:]):
                    send(message)
            elif kind == "mass":
                send(("mass", *geometry._mass_properties(geometry._read_brep(request[1]))))
            elif kind in ("faces", "face"):
                if request[1] not in faces:
                    faces[request[1]] = geometry.shape_faces(request[1])
                if kind == "faces":
                    send(("faces", len(faces[request[1]])))
                else:
                    send(("face", *geometry.mesh_face(faces[request[1]][request[2]], *request[3:])))
            elif kind in ("wire", "sheet"):
                from . import flexible

                send((kind, flexible.read_shape(kind, request[1])))
            elif kind == "decompose":
                wall, cpu = time.perf_counter(), time.process_time()
                pieces = geometry.decompose(*request[1:])
                send(("pieces", pieces, time.perf_counter() - wall, time.process_time() - cpu))
            else:
                send(("error", f"unknown request {kind!r}"))
        except Exception as exc:  # noqa: BLE001
            send(("error", f"{type(exc).__name__}: {exc}"))


if __name__ == "__main__":
    main()

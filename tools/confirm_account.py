"""The window asking which account is on a phone. Opened by
tools.watchdog and by runs started by hand; the answer goes to
data/accounts.json, and is printed for whoever is waiting for it."""

import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

sys.path.insert(0, ".")
from src import accounts, devices, jsonfile, questions


def answer(path, question, name, gifts):
    """Stores the user's answer. A reading that turned out to be an
    account already on the list is remembered as another spelling."""
    name = name.strip()
    if not name:
        return False
    accounts.save_account(name, gifts, alias=question["text"])
    questions.clear(path)
    return True


def main():
    path = Path(sys.argv[1])
    question = jsonfile.load(path)
    if not question:
        return
    known = accounts.load()
    phone = devices.load().get(question["serial"], {}).get("name", question["serial"])

    root = tk.Tk()
    root.title(f"New account on {phone}")
    root.resizable(False, False)
    root.attributes("-topmost", True)
    frame = ttk.Frame(root, padding=14)
    frame.grid()
    ttk.Label(frame, text=f"Which Pokemon GO account is on {phone}?\n"
                          "Check the spelling against the picture.").grid(sticky="w")
    picture = tk.PhotoImage(file=str(path.with_suffix(".png")))
    ttk.Label(frame, image=picture).grid(pady=10)
    name = tk.StringVar(value=question["text"])
    box = ttk.Combobox(frame, textvariable=name, values=sorted(known), width=30)
    box.grid(sticky="w")
    hint = accounts.closest(question["text"], known)
    if hint:
        ttk.Label(frame, text=f"Looks a bit like {hint}. If it is, pick it from the list.").grid(sticky="w")
    gifts = tk.BooleanVar(value=True)
    ttk.Checkbutton(frame, text="Send gifts after GO Plus reconnects", variable=gifts).grid(sticky="w", pady=8)

    def picked(_event):
        gifts.set(known.get(name.get(), {}).get("gifts", True))

    def confirm(_event=None):
        if answer(path, question, name.get(), gifts.get()):
            print(name.get().strip())
            root.destroy()

    def later():
        questions.put_off(path)
        root.destroy()

    def gone():  # the phone is back on an account we know
        if not path.exists():
            root.destroy()
        else:
            root.after(2000, gone)

    box.bind("<<ComboboxSelected>>", picked)
    buttons = ttk.Frame(frame)
    buttons.grid(sticky="e")
    ttk.Button(buttons, text="Not now", command=later).grid(row=0, column=0, padx=6)
    ttk.Button(buttons, text="Confirm", command=confirm).grid(row=0, column=1)
    root.protocol("WM_DELETE_WINDOW", later)
    root.after(2000, gone)
    root.mainloop()


if __name__ == "__main__":
    main()

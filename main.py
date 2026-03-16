from GUI import CameraApp
import tkinter as tk

def main():
    root = tk.Tk()
    app = CameraApp(root, "192.168.1.217")
    root.mainloop()

main()
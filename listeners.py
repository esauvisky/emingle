from threading import Thread
from loguru import logger
from pynput import keyboard

class KeyboardListener:
    def __init__(self):
        self.exit_event = False
        self.exit_reason = None

    def start(self):
        listener_thread = Thread(target=self._listen_keyboard, daemon=True)
        listener_thread.start()

    def request_exit(self, reason="escape"):
        self.exit_reason = reason
        self.exit_event = True

    def _listen_keyboard(self):
        with keyboard.Listener(on_press=self._on_press) as listener:
            listener.join()

    def _on_press(self, key):
        try:
            if key == keyboard.Key.esc:
                self.request_exit("escape")
                logger.info("Escape key pressed. Exiting...")
                return False
        except AttributeError:
            pass

class WxAppRunner:
    def __init__(self, app_class):
        self.app_class = app_class

    def start(self):
        app_thread = Thread(target=self._run_app, daemon=True)
        app_thread.start()
        self.app_thread = app_thread

    def _run_app(self):
        self.app_class.MainLoop()

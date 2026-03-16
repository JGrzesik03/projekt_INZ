import requests

from fileHelper import save_img_with_ts

class Fetcher:

    def __init__(self, ip):
        self.rpi_ip = ip

    def fetch_img(self, configs, log = True):
        response = requests.get("http://" + self.rpi_ip + ":5000/img", configs)

        if response.status_code == 200:
            if log:
                save_img_with_ts(response.content,'BASE')
            return response.content
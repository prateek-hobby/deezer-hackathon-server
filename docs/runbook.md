# Local voice service runbook

Set up the standalone backend using the [README](../README.md). Start the service from the root of this checkout.

```sh
PYTHONPATH=src .venv/bin/python -m realtime_voice
```

From a second terminal, run `curl http://127.0.0.1:7861/health`. A ready response confirms that the required settings are present. Check provider and audio connectivity in the browser.

Start the separate Ragam Flask app and open [Ragam](http://localhost:3000/ragam/). Give Flask and Pipecat the same dedicated `VOICE_SERVICE_TOKEN`. Flask handles signaling and the browser connects to Pipecat using SmallWebRTC. If another browser session holds the local voice slot, end voice there before connecting again.

Check two consecutive spoken turns, interruption during a reply, and reconnect. Let a preview end and check that playback waits. Ask for suggestions, reject a playing preview, then reject an offered pick and check that only the first rejection changes playback. Repeat on headphones and laptop speakers with a vocal preview. Stop the service with Ctrl+C when done.

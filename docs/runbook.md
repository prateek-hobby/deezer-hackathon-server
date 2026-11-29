# Local voice service runbook

Set up the standalone backend using the [README](../README.md). Start the service from the root of this checkout.

```sh
PYTHONPATH=src .venv/bin/python -m realtime_voice
```

From a second terminal, run `curl http://127.0.0.1:7861/health`. A ready response confirms that the required settings are present. Check provider and audio connectivity in the browser.

Start the separate Ragam Flask app and open [Ragam](http://localhost:3000/ragam/). Give Flask and Pipecat the same dedicated `VOICE_SERVICE_TOKEN`. Flask handles signaling and the browser connects to Pipecat using SmallWebRTC. If another browser session holds the local voice slot, end voice there before connecting again.

Check two consecutive spoken turns, interruption during a reply, and reconnect. Let a preview end and check that playback waits. Ask for suggestions, reject a playing preview, then reject an offered pick and check that only the first rejection changes playback. Repeat on headphones and laptop speakers with a vocal preview. Stop the service with Ctrl+C when done.

For a backend catalogue check, say “Play a song by Ed Sheeran,” then ask for the album. The first turn should log `play_track` with a catalogue match and a browser playback acknowledgement. The second should log `get_track_facts` without browser dispatch. Both reads go through the Flask catalogue on port 3000. Ranked discovery still uses Ragam's existing recommendation endpoint with the listener's browser session.

Watch `Discovery turn` and `Music tool` log entries. Use the session and turn to identify the spoken turn, then the call ID to follow catalogue lookup or browser dispatch through completion. The end log includes status and elapsed milliseconds.

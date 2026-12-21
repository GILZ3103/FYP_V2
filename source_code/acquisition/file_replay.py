"""Replay a stored SessionRecording through LSL at real speed, and receive it back (Flow 7.2, stage 6).

replay_session_recording pushes EEG, EMG and markers through three pylsl outlets with explicit
timestamps on one LSL clock, paced in chunks of activity_step_s. receive_replayed_session pulls
them through inlets, runs the section-9 EEG channel check and EMG rate check on the stream
info before taking any data, and maps each marker to the EEG time base by its LSL timestamp.
Signals are sent as double64, so replayed samples equal the stored ones.

ASSUMPTION A05 → Documentation/ASSUMPTIONS.md#a05
ASSUMPTION A07 → Documentation/ASSUMPTIONS.md#a07
ASSUMPTION A25 → Documentation/ASSUMPTIONS.md#a25
ASSUMPTION A29 → Documentation/ASSUMPTIONS.md#a29
"""

import math
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pylsl

from source_code.common.config_loader import require_eeg_channel_names, require_min_emg_sampling_rate
from source_code.datasets.session_recording import Marker, SessionRecording

# Operational LSL timing, not signal settings: both stay in code, not config (Sponsor decision, M1, 2026-12-21).
# Wait for stream discovery / the first consumer.
LSL_WAIT_TIMEOUT_S = 10.0

# The outlets are destroyed when replay returns and LSL drops what a slow receiver has not pulled yet
# (seen as a lost last chunk under load); wait this long before returning.
# ponytail: fixed 1.0 s; raise it if a slow machine still reports "replay incomplete".
LSL_FLUSH_LINGER_S = 1.0

EEG_STREAM_SUFFIX = "_EEG"
EMG_STREAM_SUFFIX = "_EMG"
MARKER_STREAM_SUFFIX = "_Markers"


def replay_session_recording(recording: SessionRecording, session_config: Mapping[str, Any], stream_name_prefix: str,
                             consumer_wait_timeout_s: float = LSL_WAIT_TIMEOUT_S) -> None:
    """Stream a SessionRecording through LSL outlets at real speed; blocks until the end.

    Streams: <prefix>_EEG and <prefix>_EMG (double64, channel labels and native rate in the
    stream info), <prefix>_Markers (string, irregular). Sample k of a signal gets the timestamp
    start + k / rate; a marker gets start + time_s, so all three share one clock (A5).

    Inputs:
        recording: the SessionRecording to replay (any native rates; A29).
        session_config: dict with activity_step_s (chunk length in seconds).
        stream_name_prefix: unique prefix for the three stream names.
        consumer_wait_timeout_s: how long the outlets wait (in total) for a receiver before streaming anyway.
    Output: None.
    Assumptions: A5, A29.
    """
    # Step 1: Flow 7.2, stage 6: three outlets on the same LSL clock.
    eeg_outlet = _make_signal_outlet(stream_name_prefix + EEG_STREAM_SUFFIX, "EEG", recording.eeg_channel_names,
                                     recording.eeg_sampling_rate_hz, recording)
    emg_outlet = _make_signal_outlet(stream_name_prefix + EMG_STREAM_SUFFIX, "EMG", recording.emg_channel_names,
                                     recording.emg_sampling_rate_hz, recording)
    marker_outlet = pylsl.StreamOutlet(pylsl.StreamInfo(
        stream_name_prefix + MARKER_STREAM_SUFFIX, "Markers", 1, pylsl.IRREGULAR_RATE, "string",
        stream_name_prefix + MARKER_STREAM_SUFFIX,
    ))

    # Step 2: wait (one shared deadline) for the receiver so no early sample is lost.
    wait_deadline_clock_s = pylsl.local_clock() + consumer_wait_timeout_s
    for outlet in (eeg_outlet, emg_outlet, marker_outlet):
        outlet.wait_for_consumers(max(0.0, wait_deadline_clock_s - pylsl.local_clock()))

    # Step 3: real speed: wait until each chunk's end time has passed, then push it with explicit timestamps.
    chunk_duration_s = session_config["activity_step_s"]
    start_clock_s = pylsl.local_clock()
    for chunk_idx in range(math.ceil(recording.duration_s / chunk_duration_s)):
        chunk_start_s = chunk_idx * chunk_duration_s
        chunk_end_s = chunk_start_s + chunk_duration_s
        time.sleep(max(0.0, start_clock_s + chunk_end_s - pylsl.local_clock()))
        _push_signal_chunk(eeg_outlet, recording.eeg_uv, recording.eeg_sampling_rate_hz,
                           chunk_start_s, chunk_end_s, start_clock_s)
        _push_signal_chunk(emg_outlet, recording.emg_uv, recording.emg_sampling_rate_hz,
                           chunk_start_s, chunk_end_s, start_clock_s)
        for marker in recording.markers:
            if chunk_start_s <= marker.time_s < chunk_end_s:
                marker_outlet.push_sample([marker.label], start_clock_s + marker.time_s)

    # Step 4: let the receiver pull the last chunks before the outlets are destroyed.
    time.sleep(LSL_FLUSH_LINGER_S)


def receive_replayed_session(stream_name_prefix: str, session_config: Mapping[str, Any], recording_duration_s: float,
                             resolve_timeout_s: float = LSL_WAIT_TIMEOUT_S,
                             emg_duration_s: float | None = None) -> SessionRecording:
    """Pull a replayed session from LSL into a SessionRecording.

    Inputs:
        stream_name_prefix: prefix used by replay_session_recording.
        session_config: dict with eeg_channel_names, emg_min_sampling_rate_hz, activity_step_s.
        recording_duration_s: length of the replayed EEG in seconds (sets the EEG sample count, and the
            EMG count too unless emg_duration_s is given).
        emg_duration_s: length of the replayed EMG in seconds when it differs from the EEG (F4); each
            stream then ends at its own length. None = same as recording_duration_s.
        resolve_timeout_s: how long to wait for each stream to appear; the pull also stops with
            TimeoutError if the data is not complete by recording_duration_s + resolve_timeout_s.
    Output:
        SessionRecording; marker time_s is measured from the first EEG sample's LSL timestamp.
    Raises:
        ConfigValidationError when the EEG channel labels differ from config (A25) or the EMG
        rate is below emg_min_sampling_rate_hz (A7); TimeoutError when a stream is missing or short.
    Assumptions: A5, A7, A25, A29.
    """
    # Step 1: find the three streams by name.
    eeg_inlet = _resolve_inlet(stream_name_prefix + EEG_STREAM_SUFFIX, resolve_timeout_s)
    emg_inlet = _resolve_inlet(stream_name_prefix + EMG_STREAM_SUFFIX, resolve_timeout_s)
    marker_inlet = _resolve_inlet(stream_name_prefix + MARKER_STREAM_SUFFIX, resolve_timeout_s)
    eeg_info = eeg_inlet.info(resolve_timeout_s)
    emg_info = emg_inlet.info(resolve_timeout_s)

    # Step 2: Flow 7.2, stage 3: EEG channel check (section 9) before any data is taken.
    # ASSUMPTION A25 → Documentation/ASSUMPTIONS.md#a25
    require_eeg_channel_names(_channel_labels(eeg_info), session_config["eeg_channel_names"])
    # Step 3: Flow 7.2, stage 4: EMG rate check (section 9).
    # ASSUMPTION A07 → Documentation/ASSUMPTIONS.md#a07
    require_min_emg_sampling_rate(emg_info.nominal_srate(), session_config["emg_min_sampling_rate_hz"])

    # Step 4: open the streams (this lets the replay start) and pull until both signals are complete.
    for inlet in (eeg_inlet, emg_inlet, marker_inlet):
        inlet.open_stream(resolve_timeout_s)
    eeg_samples, eeg_timestamps, emg_samples, emg_timestamps, marker_labels, marker_timestamps = _pull_until_complete(
        eeg_inlet, emg_inlet, marker_inlet,
        expected_eeg_sample_count=round(recording_duration_s * eeg_info.nominal_srate()),
        expected_emg_sample_count=round(
            (recording_duration_s if emg_duration_s is None else emg_duration_s) * emg_info.nominal_srate()),
        pull_timeout_s=session_config["activity_step_s"],
        deadline_clock_s=pylsl.local_clock() + recording_duration_s + resolve_timeout_s,
    )

    # Step 5: one time base: EEG and EMG must start on the same timestamp (A5), markers measured from it.
    # ASSUMPTION A05 → Documentation/ASSUMPTIONS.md#a05
    first_timestamp_s = eeg_timestamps[0]
    if abs(emg_timestamps[0] - first_timestamp_s) >= 1.0 / eeg_info.nominal_srate():
        raise ValueError("EEG and EMG first samples are more than one EEG sample apart: streams are not aligned")
    markers = [Marker(marker_timestamp_s - first_timestamp_s, label)
               for marker_timestamp_s, label in zip(marker_timestamps, marker_labels, strict=True)]

    # Step 6: pack into the standard container (channels x samples).
    return SessionRecording(
        eeg_uv=np.asarray(eeg_samples, dtype=np.float64).T, eeg_sampling_rate_hz=eeg_info.nominal_srate(),
        eeg_channel_names=_channel_labels(eeg_info),
        emg_uv=np.asarray(emg_samples, dtype=np.float64).T, emg_sampling_rate_hz=emg_info.nominal_srate(),
        emg_channel_names=_channel_labels(emg_info),
        markers=markers,
        source=eeg_info.desc().child("session").child_value("source"),
        participant_code=eeg_info.desc().child("session").child_value("participant_code"),
    )


def _make_signal_outlet(stream_name: str, stream_type: str, channel_names: Sequence[str], sampling_rate_hz: float,
                        recording: SessionRecording) -> pylsl.StreamOutlet:
    """Return a double64 outlet whose info carries the channel labels and the session identity.

    Inputs: stream_name, stream_type ("EEG"/"EMG"), channel_names (row order), sampling_rate_hz
        (native rate in Hz), recording (source and participant_code go into the info).
    Output: pylsl.StreamOutlet.
    Assumptions: A25, A29.
    """
    # Step 1: stream info at the native rate.
    stream_info = pylsl.StreamInfo(stream_name, stream_type, len(channel_names), sampling_rate_hz, "double64",
                                   stream_name)
    # Step 2: channel labels in row order, so the receiver checks by name.
    channels_element = stream_info.desc().append_child("channels")
    for channel_name in channel_names:
        channels_element.append_child("channel").append_child_value("label", channel_name)
    # Step 3: session identity (coded participant, data source).
    session_element = stream_info.desc().append_child("session")
    session_element.append_child_value("source", recording.source)
    session_element.append_child_value("participant_code", recording.participant_code)
    return pylsl.StreamOutlet(stream_info)


def _push_signal_chunk(outlet: pylsl.StreamOutlet, signal_uv: np.ndarray, sampling_rate_hz: float,
                       chunk_start_s: float, chunk_end_s: float, start_clock_s: float) -> None:
    """Push the samples whose times fall in [chunk_start_s, chunk_end_s), each with its own timestamp.

    Inputs: outlet, signal_uv (channels x samples, µV), sampling_rate_hz, chunk bounds in seconds,
        start_clock_s (LSL time of sample 0).
    Output: None.
    Assumptions: A5.
    """
    first_sample = min(round(chunk_start_s * sampling_rate_hz), signal_uv.shape[1])
    end_sample = min(round(chunk_end_s * sampling_rate_hz), signal_uv.shape[1])
    if end_sample <= first_sample:
        return
    sample_timestamps_s = start_clock_s + np.arange(first_sample, end_sample) / sampling_rate_hz
    outlet.push_chunk(np.ascontiguousarray(signal_uv[:, first_sample:end_sample].T), sample_timestamps_s.tolist())


def _resolve_inlet(stream_name: str, resolve_timeout_s: float) -> pylsl.StreamInlet:
    """Return an inlet for the LSL stream called stream_name.

    Inputs: stream_name, resolve_timeout_s (seconds to wait for the stream).
    Output: pylsl.StreamInlet; raises TimeoutError if the stream does not appear.
    Assumptions: A5.
    """
    stream_infos = pylsl.resolve_byprop("name", stream_name, 1, resolve_timeout_s)
    if not stream_infos:
        raise TimeoutError(f"LSL stream {stream_name!r} not found within {resolve_timeout_s} s")
    return pylsl.StreamInlet(stream_infos[0])


def _channel_labels(stream_info: pylsl.StreamInfo) -> list[str]:
    """Return the channel labels listed in a full stream info.

    Inputs: stream_info (full info from StreamInlet.info()).
    Output: list of channel label strings, in stream channel order.
    Assumptions: A25 (channels are checked by name).
    """
    channel_labels = []
    channel_element = stream_info.desc().child("channels").child("channel")
    while not channel_element.empty():
        channel_labels.append(channel_element.child_value("label"))
        channel_element = channel_element.next_sibling()
    return channel_labels


def _pull_until_complete(eeg_inlet: pylsl.StreamInlet, emg_inlet: pylsl.StreamInlet, marker_inlet: pylsl.StreamInlet,
                         expected_eeg_sample_count: int, expected_emg_sample_count: int,
                         pull_timeout_s: float, deadline_clock_s: float) -> tuple[list, list, list, list, list, list]:
    """Pull EEG, EMG and markers until both signals hold their expected sample counts, then drain markers.

    Inputs: the three inlets, expected sample counts, pull_timeout_s (seconds per pull),
        deadline_clock_s (LSL time after which TimeoutError is raised).
    Output: (eeg_samples, eeg_timestamps, emg_samples, emg_timestamps, marker_labels, marker_timestamps).
    Assumptions: A5.
    """
    eeg_samples, eeg_timestamps, emg_samples, emg_timestamps = [], [], [], []
    marker_labels, marker_timestamps = [], []

    # Step 1: pull the signals (and markers as they arrive) until both are complete.
    while len(eeg_samples) < expected_eeg_sample_count or len(emg_samples) < expected_emg_sample_count:
        if pylsl.local_clock() > deadline_clock_s:
            raise TimeoutError(
                f"replay incomplete: EEG {len(eeg_samples)}/{expected_eeg_sample_count}, "
                f"EMG {len(emg_samples)}/{expected_emg_sample_count} samples"
            )
        for inlet, samples, timestamps, expected_count in (
                (eeg_inlet, eeg_samples, eeg_timestamps, expected_eeg_sample_count),
                (emg_inlet, emg_samples, emg_timestamps, expected_emg_sample_count)):
            if len(samples) >= expected_count:
                continue   # F4: a finished (shorter) stream must not slow the pull of the other one
            chunk_samples, chunk_timestamps = inlet.pull_chunk(timeout=pull_timeout_s)
            samples.extend(chunk_samples)
            timestamps.extend(chunk_timestamps)
        chunk_markers, chunk_marker_timestamps = marker_inlet.pull_chunk(timeout=0.0)
        marker_labels.extend(marker_sample[0] for marker_sample in chunk_markers)
        marker_timestamps.extend(chunk_marker_timestamps)

    # Step 2: markers travel on their own connection: drain until a pull comes back empty.
    while True:
        chunk_markers, chunk_marker_timestamps = marker_inlet.pull_chunk(timeout=pull_timeout_s)
        if not chunk_markers:
            break
        marker_labels.extend(marker_sample[0] for marker_sample in chunk_markers)
        marker_timestamps.extend(chunk_marker_timestamps)

    return (eeg_samples[:expected_eeg_sample_count], eeg_timestamps[:expected_eeg_sample_count],
            emg_samples[:expected_emg_sample_count], emg_timestamps[:expected_emg_sample_count],
            marker_labels, marker_timestamps)

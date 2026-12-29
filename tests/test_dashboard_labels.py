"""The dashboard must say when its data is from, not when the page was opened."""

import os
from unittest.mock import Mock

import pytest

pytest.importorskip("streamlit.testing.v1")
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(__file__), "..", "src", "frontend", "app.py")
READING = {"aqi": 68.56, "timestamp": "2026-12-28T23:00:00+05:00", "pm2_5": 24.3}
ALERTS = {
    "alert_level": "warning",
    "current_aqi": 68.56,
    "peak_aqi_predicted": 90.0,
    "peak_time": "2026-12-30T10:00:00+05:00",
}


def open_page(monkeypatch, page, reading):
    """Open one dashboard page against a fake API and return everything it shows."""
    replies = {
        "/models": {"available_models": ["lightgbm"], "default_model": "lightgbm"},
        "/current-aqi": reading,
        "/alerts": ALERTS,
    }

    def fake_get(url, **kwargs):
        for path, body in replies.items():
            if url.endswith(path) and body is not None:
                return Mock(json=lambda body=body: body)
        raise requests.ConnectionError(url)

    monkeypatch.setattr(requests, "get", fake_get)
    st.cache_data.clear()
    app = AppTest.from_file(APP, default_timeout=60).run()
    if page != "Home":
        app.sidebar.radio[0].set_value(page).run()
    assert not app.exception
    shown = [e.value for e in [*app.markdown, *app.caption, *app.subheader]]
    return "\n".join(shown + [m.label for m in app.metric])


@pytest.mark.parametrize("page", ["Home", "Health Guidance", "Alerts"])
def test_page_shows_the_time_of_the_data(monkeypatch, page):
    shown = open_page(monkeypatch, page, READING)
    assert "| Data from: 28 Dec 2026, 11:00 PM PKT" in shown
    assert "Latest AQI" in shown
    assert "Current AQI" not in shown
    assert "Last Updated" not in shown


@pytest.mark.parametrize("timestamp", ["2026-12-28T18:00:00Z", "2026-12-28T23:00:00"])
def test_time_is_shown_in_hyderabad_time(monkeypatch, timestamp):
    shown = open_page(monkeypatch, "Home", {**READING, "timestamp": timestamp})
    assert "Data from: 28 Dec 2026, 11:00 PM PKT" in shown


@pytest.mark.parametrize("reading", [None, {"aqi": 68.56}, {"aqi": 68.56, "timestamp": "not a time"}])
def test_no_time_is_shown_when_it_is_unknown(monkeypatch, reading):
    shown = open_page(monkeypatch, "Home", reading)
    assert "Data from" not in shown
    assert "Last Updated" not in shown


def test_page_without_the_latest_aqi_shows_no_time(monkeypatch):
    assert "Data from" not in open_page(monkeypatch, "Model Info", READING)

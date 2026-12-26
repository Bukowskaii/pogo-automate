"""Putting a USB-connected phone into fixed-port wireless ADB (TCP mode).

Shared by tools.wireless_setup (the one-shot, by hand) and the GO Plus
watchdog (automatically, every check). TCP mode lasts only until the
phone reboots, and after a reboot nobody remembers to re-run setup --
so the watchdog calls ensure_wireless() each loop: if the phone is on
USB but has no live Wi-Fi transport, it re-enables TCP mode and
reconnects. Plugging the phone in after a restart is then all it takes.

Every adb call here is pinned with an explicit `-s` to the USB serial
or the Wi-Fi address it's checking, never the client's current
transport, so this can't act on the wrong phone.
"""

import re
import time

from src.adb_client import AdbError, is_network_transport, load_wireless_devices, remember_wireless_address

DEFAULT_PORT = 5555


class WirelessSetupError(AdbError):
    """The phone is on USB but couldn't be put on Wi-Fi ADB; the message
    says why and what to do."""


def _on(adb, transport, command, timeout=10):
    return adb._adb(["-s", transport, "shell", command], timeout=timeout, targeted=False)


def _hw_serial(adb, transport):
    # Uncached on purpose: a stale cache entry could map an address to the
    # phone that used to hold that IP.
    return _on(adb, transport, "getprop ro.serialno").strip()


def wifi_ip(adb, usb_serial):
    m = re.search(r"inet (\d+\.\d+\.\d+\.\d+)/", _on(adb, usb_serial, "ip -o -4 addr show wlan0"))
    return m.group(1) if m else None


def live_wifi_transport(adb, serial, states=None):
    """An online network transport reaching `serial`, or None."""
    states = states if states is not None else dict(adb.list_devices())
    for t, st in states.items():
        if st != "device" or not is_network_transport(t):
            continue
        try:
            if _hw_serial(adb, t) == serial:
                return t
        except AdbError:
            continue
    return None


def _ensure_wifi_on(adb, usb_serial, log, wait_s=20):
    ip = wifi_ip(adb, usb_serial)
    if ip:
        return ip
    # Seen live 2026-11-19: the S25 came back from a reboot with Wi-Fi off.
    log(f"{usb_serial}: no Wi-Fi address on wlan0 -- turning Wi-Fi on")
    try:
        _on(adb, usb_serial, "cmd wifi set-wifi-enabled enabled")
    except AdbError as e:
        log(f"{usb_serial}: couldn't enable Wi-Fi ({e})")
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        time.sleep(2)
        ip = wifi_ip(adb, usb_serial)
        if ip:
            return ip
    return None


def enable_wireless(adb, usb_serial, port=DEFAULT_PORT, log=print, force_tcpip=False):
    """Phone must be online over USB as `usb_serial`. Turns Wi-Fi on if
    needed, switches adbd to TCP `port` (unless it's already listening
    there), connects, checks the address really is this phone, and
    remembers it. Returns the ip:port. Raises WirelessSetupError."""
    ip = _ensure_wifi_on(adb, usb_serial, log)
    if not ip:
        raise WirelessSetupError(f"{usb_serial} has no Wi-Fi address on wlan0 -- connect it to your home Wi-Fi.")
    address = f"{ip}:{port}"

    try:
        current = _on(adb, usb_serial, "getprop service.adb.tcp.port").strip()
    except AdbError:
        current = ""
    if force_tcpip or current != str(port):
        log(f"{usb_serial}: switching adbd to TCP port {port} (was {current or 'off'})")
        # adbd restarts, so the USB link blips for a second or two; anything
        # else using this phone rides that out via AdbClient's reconnect.
        adb._adb(["-s", usb_serial, "tcpip", str(port)], targeted=False)
        time.sleep(3)

    states = dict(adb.list_devices())
    if states.get(address) not in (None, "device"):
        # A dead link lingers as "offline" and `adb connect` just says
        # "already connected" to it.
        try:
            adb._adb(["disconnect", address], timeout=10, targeted=False)
        except AdbError:
            pass
    for _ in range(5):
        if adb.connect(address):
            break
        time.sleep(2)
    else:
        raise WirelessSetupError(
            f"Could not `adb connect {address}`. Is this PC on the same network as the phone? "
            f"(Check that no firewall/AP client isolation blocks port {port}.)")

    for _ in range(10):
        states = dict(adb.list_devices())
        if states.get(address) == "device":
            break
        time.sleep(1)
    else:
        raise WirelessSetupError(
            f"Connected to {address} but it's '{states.get(address)}' -- accept the "
            "'Allow USB debugging' prompt on the phone if one appeared.")
    hw = _hw_serial(adb, address)
    if hw != usb_serial:
        raise WirelessSetupError(f"{address} answered as {hw}, not {usb_serial} -- not remembering it.")
    remember_wireless_address(hw, address)
    return address


def ensure_wireless(adb, serial, port=DEFAULT_PORT, log=print):
    """The watchdog's per-check hook. Does nothing (returns None) unless
    `serial` is plugged in over USB; then returns its live Wi-Fi address,
    re-enabling wireless ADB first if it isn't up. Raises
    WirelessSetupError if that fails."""
    states = dict(adb.list_devices())
    if states.get(serial) != "device":
        return None
    live = live_wifi_transport(adb, serial, states)
    if live:
        return live
    # TCP mode may still be on (e.g. the PC side dropped the link, or
    # the IP changed): the remembered address alone might do.
    remembered = load_wireless_devices().get(serial)
    log(f"{serial} is on USB but not on wireless ADB -- re-enabling")
    if remembered and adb.connect(remembered):
        for _ in range(5):
            if dict(adb.list_devices()).get(remembered) == "device":
                try:
                    if _hw_serial(adb, remembered) == serial:
                        return remembered
                except AdbError:
                    pass
                break
            time.sleep(1)
    return enable_wireless(adb, serial, port=port, log=log)

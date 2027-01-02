"""Registry of known screens, identified by one or more anchor templates.

Each entry maps a screen name to a list of anchors (in templates/)
where a match on ANY of them means we're on that screen. Multiple
anchors exist because some screens don't have one pixel-stable region
to crop -- e.g. a friend's profile is tinted by their team color and
shifts vertically with badges like "Lucky Friend", so no single fixed
crop reliably identifies it across every friend. Matching on "either
the active or disabled SEND GIFT icon is present, wherever it is"
is what's actually stable, not a fixed-position crop.

An anchor is either a plain template name (searched across the whole
screenshot), or a (template_name, region) tuple where region is
(x1_frac, y1_frac, x2_frac, y2_frac) -- screen fractions restricting
where the match is allowed to be found. Use a region when an anchor is
generic enough to risk matching something unrelated elsewhere in the
frame -- confirmed live: the overworld Poke Ball button anchor, being
just a plain red/white circle, matched a friend's Poke Ball-themed
avatar cosmetic near the top of their profile screen. The button only
ever legitimately appears in the bottom action bar, so restricting the
search there rules out that whole class of false match regardless of
template/threshold tuning.

Anchor sets must be validated to not collide across screens. (This used
to point at a tools/map_screens.py that no longer exists.) The check
that matters is: score a new anchor against captures of every OTHER
screen and confirm a wide margin below DEFAULT_MATCH_THRESHOLD. The
saved captures under screenshots/scan_*/ make that cheap for the
friends-list screen in particular -- which_gift_header_1080x2400 was
scored against 310 of them and peaked at 0.295, against a 0.85
threshold, before being registered below.
"""

SCREENS = {
    # Bottom quarter only, and only at full brightness. Matching ignores
    # brightness, so the ball still scored 0.999 through the dimming behind
    # a pop-up card (seen live 2026-12-22, a Weekly Challenge card on the
    # S25) and the card passed for the open map. Over every saved capture
    # the ball's mean brightness is 1.00x the template's on the real map,
    # 0.39x under that card and 0.12x under the phone's touch lock.
    "overworld": [("screen_overworld", (0.0, 0.75, 1.0, 1.0), {"min_brightness": 0.75})],
    # Anchored on the ACTIVE "ME" tab label + its underline, matched as a
    # dark-ink mask (template_matcher.INK_MAX_CHANNEL) in the top-left of
    # the screen only. The old anchor, screen_player_profile_me, was a crop
    # of one account's own profile (name, avatar, Valor background), so it
    # scored 0.17 on the S20 FE's account and also stopped matching on the
    # S25 once the avatar changed. Confirmed live: open_profile then landed
    # on an unrecognised 'None' and the run died instead of switching to
    # FRIENDS -- the reported case was the S25 opening on ME with a green
    # notification dot beside the FRIENDS label. Nothing near FRIENDS (or
    # its dot) is part of this anchor.
    #
    # One per screen size because the label glyphs render differently on
    # the two phones (cross-device best 0.74 even with a scale sweep).
    # Validated 2026-11-05: 1.000 on its own device's live ME screen,
    # 0.18-0.21 on the live friends list, and <=0.384 across 676 saved
    # non-ME captures (scan_*/ friends lists etc.).
    #
    # The "light" pair covers a buddy with a photo background: the header
    # becomes that photo and the active ME label + underline turn white,
    # which the dark-ink anchors can't see at all (see
    # template_matcher.LIGHT_INK_MIN_CHANNEL). Validated 2026-11-22 on the
    # S25 Ultra (LA-skyline Gardevoir): 0.934 on the live ME screen, and
    # <=0.334 across 693 saved non-ME captures. The 1080x2400 light anchor
    # is the same construction but not yet seen live on the S20 FE.
    "player_profile_me": [
        ("me_tab_active_1080x2400", (0.0, 0.0, 0.34, 0.15), {"ink": True}),
        ("me_tab_active_1080x2340", (0.0, 0.0, 0.34, 0.15), {"ink": True}),
        ("me_tab_active_1080x2400", (0.0, 0.0, 0.34, 0.15), {"ink": "light"}),
        ("me_tab_active_1080x2340", (0.0, 0.0, 0.34, 0.15), {"ink": "light"}),
    ],
    "friends_list": ["screen_friends_list"],
    # The full-screen sort menu opened by the friends list's bottom-right
    # sort button (see GiftStateMachine.ensure_gift_sort). Anchored on the
    # "CAN RECEIVE A GIFT" option label, bottom part of the screen only.
    # Captured live on the S25 Ultra 2026-11-05: 1.000 on the menu
    # (whichever option is selected), 0.17 on the friends list. The menu
    # hides the ME/FRIENDS tab row, so friends_list can't match under it.
    "friends_sort_menu": [("sort_option_can_receive", (0.0, 0.6, 1.0, 1.0))],
    # Anchored on the BATTLE label (bottom-right of the icon row), which
    # sits at a fixed position regardless of team color, SEND GIFT
    # active/disabled state, or 3- vs 4-icon layout. The SEND GIFT icon
    # itself was tried first and rejected -- see src/color_probe.py.
    # Two anchors: BATTLE renders at a smaller scale when a 4th icon
    # (REMOTE TRADE) is present, and cv2.matchTemplate isn't
    # scale-invariant -- confirmed live, a 3-icon-layout anchor scored
    # 0.61 against a 4-icon friend but 0.94 once scaled to match.
    "friend_detail": ["screen_friend_detail", "screen_friend_detail_4icon"],
    "gift_preview": ["gift_open_pill"],
    # Two anchors for the same header, for the same reason friend_detail
    # has two: cv2.matchTemplate isn't scale-invariant, and this banner
    # renders at subtly different glyph sizes across devices.
    #
    # The original which_gift_header was marginal-to-failing on BOTH test
    # phones -- 0.482 at native scale on each, and even at its best scale
    # (1.05x) only 0.876 on the S25 Ultra and 0.809 on the S20 FE, i.e.
    # below threshold there. That is why send_gift was the single most
    # common crash in logs/: the picker was on screen and unrecognisable.
    # A tighter, text-only crop was tried first and scored WORSE (0.776
    # FE / 0.839 S25), which rules out the background gradient as the
    # cause -- it's the glyph rendering itself that differs.
    #
    # which_gift_header_1080x2400 was re-captured live off the S20 FE and
    # scores 1.000 there and 0.923 on the S25 Ultra -- both at NATIVE
    # scale, so neither device needs a scale sweep to see this screen any
    # more. The original is kept as a second anchor: it presumably still
    # matches cleanly on whatever device it was captured from, and an
    # extra anchor only costs a match on screens that aren't this one.
    "gift_picker": ["which_gift_header_1080x2400", "which_gift_header"],
    "gift_send_confirm": ["screen_gift_send_confirm"],
    "mystery_postcard": ["screen_mystery_postcard"],
    "locked": ["screen_locked"],
    # "Oh? 3 Eggs ready to hatch!" -- waits for a tap, has no X. Anchored
    # on the "Oh?" alone, since the line below it has the egg count in it.
    # Captured live on the S25 2026-12-22: <=0.38 on 704 other captures.
    "eggs_ready": [("screen_eggs_ready", (0.0, 0.1, 1.0, 0.5))],
    # "Stay Aware of Your Surroundings", shown when the game starts: seen
    # on the FE 2026-12-23 after it had restarted. Has only an OK button.
    # Either the headline or the walking figure will do, in case the
    # wording varies: <=0.40 and <=0.53 on 313 other captures.
    "safety_warning": [
        ("screen_safety_warning", (0.0, 0.4, 1.0, 0.7)),
        ("screen_safety_warning_walker", (0.2, 0.2, 0.8, 0.6)),
    ],
    # "Weather warning", over the map, with only an "I AM SAFE" button: seen
    # on the FE 2027-01-02, where it blocked every reconnect tap. Either the
    # "!" in its triangle or the button will do: <=0.62 on 734 other captures.
    "weather_warning": [
        ("screen_weather_warning", (0.3, 0.3, 0.7, 0.5)),
        ("weather_warning_ok", (0.2, 0.55, 0.8, 0.8)),
    ],
}

# Cards that leave the map behind them at full brightness, so the overworld's
# own anchor still matches. With one of these up, it isn't the overworld.
CARDS_OVER_BRIGHT_MAP = ("weather_warning",)

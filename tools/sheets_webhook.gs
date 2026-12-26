// Google Apps Script Web App that receives a JSON object of named
// fields from pogo_automate and appends them as one wide row to the
// "Friendship Logging" tab -- one row per event (a roster scan
// observation, or a gift-send outcome), with blank cells for whatever
// fields that event type doesn't populate. Deploy: Extensions > Apps
// Script (paste this, replacing any boilerplate) > Deploy > New
// deployment > type "Web app" > Execute as "Me" > Who has access
// "Anyone" > Deploy. Copy the resulting /exec URL into
// SHEETS_WEBHOOK_URL in the project's .env file (see .env.example).
//
// "Anyone" is required because the Python side posts here with no
// Google auth of its own -- the URL itself (long, unguessable) is the
// only thing gating access, which is the standard tradeoff for this
// kind of personal single-sheet webhook.

// [Sheet column header, JSON field name from Python]
var FIELDS = [
  ["Timestamp", "timestamp"],
  ["Friend", "friend"],
  ["LuckyFriend", "lucky_friend"],
  ["Online", "online"],
  ["GiftFromThem", "gift_from_them"],
  ["GiftPendingFromMe", "gift_pending_from_me"],
  ["FriendshipTierEstimate", "hearts_relative_fill"],  // 0-5, fractional (e.g. 4.46 = tier 4/Best, 46% toward 5/Forever)
  ["GiftReceivedTime", "gift_received_time"],  // populated only when GiftFromThem is true
  ["LastOnlineTime", "last_online_time"],      // populated only when GiftFromThem is false
  ["GiftSent", "gift_sent"],
  ["Device", "device"],    // ADB serial the run used
  ["Account", "account"]   // OCR'd trainer name -- device and account aren't reliably 1:1
];

function doPost(e) {
  var sheet = SpreadsheetApp.getActiveSpreadsheet().getSheetByName("Friendship Logging");
  var data = JSON.parse(e.postData.contents);

  // Always enforce the header row (not just when the sheet is empty) --
  // otherwise rows from an earlier column layout leave a stale header
  // that no longer matches, and new data lands mislabeled.
  var headerRow = FIELDS.map(function(f) { return f[0]; });
  sheet.getRange(1, 1, 1, headerRow.length).setValues([headerRow]);

  var row = FIELDS.map(function(f) {
    var key = f[1];
    return (key in data) ? data[key] : "";
  });
  sheet.appendRow(row);

  return ContentService.createTextOutput(JSON.stringify({status: "ok"}))
    .setMimeType(ContentService.MimeType.JSON);
}

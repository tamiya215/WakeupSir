import Foundation

struct Alarm: Codable, Identifiable {
    var id = UUID()
    var enabled = true
    var wake = 420
    var deadline: Int?
    var days = Set<Int>()
    var sound = "아날로그 차임"
    var volume = 65
    var snooze = 5
    var allowSnooze = true
    var cutoff = "마감 5분 전"
    var verification = "직접 확인"
    var intensity = "단계적 증가"
    var reason = ""
    var speak = false
    var voice = "차분한 음성"
    var playback = 0

    static let weekdays = ["일", "월", "화", "수", "목", "금", "토"]
    var repeatLabel: String {
        if days.isEmpty { return "안 함" }
        if days.count == 7 { return "매일" }
        if days == Set(1...5) { return "평일" }
        if days == [0, 6] { return "주말" }
        return days.sorted().map { Self.weekdays[$0] + "요일" }.joined(separator: " ")
    }

    var grace: Int? {
        deadline.map { ($0 - wake + 1440) % 1440 }
    }

    static func time(_ minutes: Int, twelveHour: Bool = false) -> String {
        let hour = minutes / 60
        let shown = twelveHour ? (hour + 11) % 12 + 1 : hour
        return String(format: "%02d:%02d", shown, minutes % 60)
    }
}

struct AlarmStore {
    private let url: URL

    init(directory: URL = .applicationSupportDirectory) {
        url = directory.appendingPathComponent("alarms.json")
    }

    func load() throws -> [Alarm] {
        guard FileManager.default.fileExists(atPath: url.path) else { return [] }
        return try JSONDecoder().decode([Alarm].self, from: Data(contentsOf: url))
    }

    func save(_ alarms: [Alarm]) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try JSONEncoder().encode(alarms).write(to: url, options: .atomic)
    }
}

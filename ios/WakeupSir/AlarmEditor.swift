import SwiftUI

struct SettingRow: View {
    let title: String
    let value: String
    var icon = "Chevron"

    var body: some View {
        HStack {
            Text(title).font(.system(size: 16, weight: .medium))
            Spacer()
            Text(value).font(.system(size: 14)).foregroundStyle(Color.muted)
            Image(icon)
        }
        .frame(minHeight: 49)
        .contentShape(Rectangle())
    }
}

struct Choice: View {
    let title: String
    @Binding var selection: String
    let values: [String]
    var icon = "Chevron"

    var body: some View {
        Menu {
            Picker(title, selection: $selection) {
                ForEach(values, id: \.self) { Text($0).tag($0) }
            }
        } label: {
            SettingRow(title: title, value: selection, icon: icon)
        }.buttonStyle(.plain)
    }
}

struct AlarmEditor: View {
    @Environment(\.dismiss) private var dismiss
    @State var alarm: Alarm
    let adding: Bool
    let save: (Alarm) -> Void
    @State private var editingDeadline = false
    @State private var details = false
    @State private var reason = false
    @State private var volume = false

    var body: some View {
        ScrollView {
            VStack(spacing: 14) {
                Header(title: adding ? "알람 추가" : "알람 편집", back: "Cancel", cancel: { dismiss() }) {
                    save(alarm)
                }
                HStack(spacing: 0) {
                    timeTab("기상 시간", alarm.wake, false)
                    timeTab("데드라인", alarm.deadline, true)
                }
                .padding(5).background(Color.black.opacity(0.04), in: Capsule())
                timePicker
                    .padding(.bottom, -8)
                Text(alarm.grace.map { "기상 유예 시간 \($0)분" } ?? "일반 기상 알람으로 작동")
                    .font(.system(size: 13)).foregroundStyle(Color.muted)
                repeatDays
                VStack(spacing: 0) {
                    Choice(title: "알람음", selection: $alarm.sound, values: ["아날로그 차임", "벨", "새소리"])
                    Divider()
                    Button { volume = true } label: {
                        SettingRow(title: "알람 음량", value: "\(alarm.volume)%")
                    }
                    Divider()
                    Menu {
                        Picker("다시 울리기", selection: $alarm.snooze) {
                            ForEach([3, 5, 10, 15], id: \.self) { Text("\($0)분").tag($0) }
                        }
                    } label: { SettingRow(title: "다시 울리기", value: "\(alarm.snooze)분") }
                    Divider()
                    Button { details = true } label: {
                        SettingRow(title: "데드라인 상세 설정", value: alarm.deadline == nil ? "설정 안 함" : alarm.intensity,
                                   icon: alarm.deadline == nil ? "Chevron1" : "Chevron")
                    }.disabled(alarm.deadline == nil).opacity(alarm.deadline == nil ? 0.45 : 1)
                }.padding(.horizontal, 18).background(Color.panel, in: RoundedRectangle(cornerRadius: 21))
                Button { reason = true } label: {
                    HStack {
                        VStack(alignment: .leading, spacing: 10) {
                            Text("왜 일어나야 하나요?").font(.headline)
                            Text(alarm.reason.isEmpty ? "기상 이유를 남겨보세요." : alarm.reason)
                                .font(.subheadline).foregroundStyle(Color.muted).lineLimit(1)
                        }
                        Spacer()
                        Image("Chevron")
                    }.padding(18).background(Color.panel, in: RoundedRectangle(cornerRadius: 21))
                }
            }.padding(.horizontal, 18)
        }
        .buttonStyle(.plain)
        .foregroundStyle(Color.ink).background(Ivory())
        .fullScreenCover(isPresented: $details) { DeadlineSettings(alarm: $alarm) }
        .fullScreenCover(isPresented: $reason) { ReasonEditor(alarm: $alarm) }
        .sheet(isPresented: $volume) {
            VStack(spacing: 18) {
                Text("알람 음량 \(alarm.volume)%").font(.headline)
                Slider(value: Binding(get: { Double(alarm.volume) }, set: { alarm.volume = Int($0) }), in: 0...100, step: 1)
                Button("완료") { volume = false }
            }.padding(24).presentationDetents([.height(200)])
        }
    }

    private func timeTab(_ title: String, _ time: Int?, _ deadline: Bool) -> some View {
        Button { editingDeadline = deadline } label: {
            VStack(spacing: 3) {
                Text(title).font(.system(size: 13)).foregroundStyle(Color.muted)
                Text(time.map { Alarm.time($0) } ?? "설정 안 함")
                    .font(.system(size: time == nil ? 18 : 24, weight: .medium))
                    .foregroundStyle(deadline ? Color.red : Color.ink)
            }.frame(maxWidth: .infinity, minHeight: 54)
                .background(editingDeadline == deadline ? Color.white.opacity(0.6) : .clear, in: Capsule())
        }
    }

    private var timePicker: some View {
        let time = editingDeadline ? alarm.deadline : alarm.wake
        let value = time ?? (alarm.wake + 30) % 1440
        let period = Binding(get: { time == nil ? -1 : value / 720 }, set: { index in
            if index == -1 { alarm.deadline = nil }
            else { updateTime(index * 720 + value % 720) }
        })
        return HStack(spacing: 0) {
            Picker("오전/오후", selection: period) {
                if editingDeadline { Text("설정 안 함").tag(-1) }
                Text("오전").tag(0)
                Text("오후").tag(1)
            }.frame(maxWidth: .infinity)
            if time == nil {
                ForEach(0..<2) { _ in
                    VStack(spacing: 8) {
                        ForEach(0..<5) { index in
                            Text("—").font(.title2).foregroundStyle(Color.muted.opacity(index == 2 ? 0.7 : 0.3))
                        }
                    }.frame(width: 80)
                }
            } else {
                Picker("시", selection: Binding(get: { value / 60 % 12 }, set: {
                    updateTime(value / 720 * 720 + $0 * 60 + value % 60)
                })) {
                    ForEach(0..<12) { Text($0 == 0 ? "12" : String($0)).tag($0) }
                }.frame(width: 80)
                Picker("분", selection: Binding(get: { value % 60 }, set: {
                    updateTime(value / 60 * 60 + $0)
                })) {
                    ForEach(0..<60) { Text(String(format: "%02d", $0)).tag($0) }
                }.frame(width: 80)
            }
        }.pickerStyle(.wheel).frame(height: 146).clipped()
    }

    private func updateTime(_ minutes: Int) {
        if editingDeadline { alarm.deadline = minutes }
        else { alarm.wake = minutes }
    }

    private var repeatDays: some View {
        VStack(spacing: 10) {
            HStack {
                Text("반복").font(.headline)
                Spacer()
                Text(alarm.repeatLabel).font(.subheadline).foregroundStyle(Color.muted)
            }
            Divider()
            HStack(spacing: 3) {
                ForEach(0..<7) { day in
                    let active = alarm.days.contains(day)
                    Button {
                        if active { alarm.days.remove(day) }
                        else { alarm.days.insert(day) }
                    } label: {
                        Text(Alarm.weekdays[day]).font(.system(size: 16, weight: .medium))
                            .foregroundStyle(active ? Color.orange : Color.muted)
                            .frame(maxWidth: .infinity, minHeight: 44)
                            .background(active ? Color.accent.opacity(0.17) : Color.black.opacity(0.04), in: Circle())
                    }.accessibilityLabel(Alarm.weekdays[day] + "요일").accessibilityValue(active ? "선택됨" : "선택 안 됨")
                }
            }
        }.padding(.horizontal, 16).padding(.vertical, 12).background(Color.panel, in: RoundedRectangle(cornerRadius: 21))
    }
}

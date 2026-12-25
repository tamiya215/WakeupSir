import SwiftUI

@main
struct WakeupSirApp: App {
    var body: some Scene {
        WindowGroup {
            Home()
                .preferredColorScheme(.light)
                .tint(.orange)
        }
    }
}

extension Color {
    static let accent = Color(red: 1, green: 0.54, blue: 0.19)
    static let muted = Color(white: 0.46)
    static let ink = Color(white: 0.14)
    static let panel = Color.white.opacity(0.36)
}

struct Ivory: View {
    var body: some View {
        LinearGradient(stops: [
            .init(color: Color(red: 0.98, green: 0.97, blue: 0.965), location: 0),
            .init(color: Color(red: 0.965, green: 0.94, blue: 0.93), location: 0.47),
            .init(color: Color(red: 0.94, green: 0.906, blue: 0.886), location: 1)
        ], startPoint: .top, endPoint: .bottom).ignoresSafeArea()
    }
}

struct ClockImage: View {
    var body: some View {
        Image("PhotographicHardwareRender")
            .resizable().scaledToFit()
            .accessibilityLabel("WakeupSir 알람시계")
    }
}

struct Header: View {
    let title: String
    var back = "Back332"
    let cancel: () -> Void
    var save: (() -> Void)?

    var body: some View {
        HStack {
            Button(action: cancel) {
                Image(back).frame(width: 44, height: 44).background(Color.panel, in: Circle())
            }.accessibilityLabel(back == "Cancel" ? "취소" : "뒤로")
            Spacer()
            if let save {
                Button(action: save) {
                    Image("Save").frame(width: 42, height: 42).background(Color.accent, in: Circle())
                }.accessibilityLabel("저장")
            }
        }
        .overlay { Text(title).font(.system(size: 21, weight: .bold)) }
        .padding(.top, 14)
    }
}

struct Home: View {
    @State private var alarms: [Alarm] = []
    @State private var selected: Alarm?
    @State private var demo: Alarm?
    @State private var settings = false
    @State private var device = false
    @State private var error: String?
    @State private var ready = false
    private let store = AlarmStore()

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                if settings {
                    SettingsScreen(device: $device)
                } else {
                    alarmList
                }
            }
            HStack(spacing: 0) {
                tab("홈", false)
                tab("설정", true)
            }
            .padding(5)
            .frame(maxWidth: 288)
            .background(.ultraThinMaterial, in: Capsule())
            .overlay { Capsule().stroke(.white.opacity(0.8)) }
            .shadow(color: .black.opacity(0.08), radius: 12, y: 5)
            .padding(.top, 10)
        }
        .foregroundStyle(Color.ink)
        .background(Ivory())
        .task {
            guard !ready else { return }
            do {
                alarms = try store.load()
                ready = true
            } catch {
                self.error = "저장된 알람을 읽지 못했습니다."
            }
        }
        .fullScreenCover(item: $selected) { alarm in
            AlarmEditor(alarm: alarm, adding: !alarms.contains { $0.id == alarm.id }) { edited in
                persist(alarms.filter { $0.id != edited.id } + [edited])
            }
        }
        .fullScreenCover(isPresented: $device) { DeviceScreen() }
        .fullScreenCover(item: $demo) { WakePreview(alarm: $0) }
        .alert("알람", isPresented: Binding(get: { error != nil }, set: { if !$0 { error = nil } })) {
            Button("확인") { error = nil }
        } message: { Text(error ?? "") }
    }

    private func tab(_ label: String, _ isSettings: Bool) -> some View {
        Button { settings = isSettings } label: {
            Image(systemName: isSettings ? "gearshape" : "house")
                .symbolVariant(settings == isSettings ? .fill : .none)
                .font(.system(size: 23, weight: .medium))
                .accessibilityLabel(label)
                .accessibilityAddTraits(settings == isSettings ? .isSelected : [])
                .foregroundStyle(settings == isSettings ? Color.accent : Color.ink)
                .frame(maxWidth: .infinity, minHeight: 56)
                .background(settings == isSettings ? Color.black.opacity(0.03) : .clear, in: Capsule())
        }
    }

    private var alarmList: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Button { device = true } label: { Image("Settings").frame(width: 44, height: 44) }
                    .accessibilityLabel("기기 설정")
                Spacer()
                Button { selected = Alarm() } label: {
                    Image("Add").frame(width: 44, height: 44).background(Color.panel, in: Circle())
                }.disabled(!ready).accessibilityLabel("알람 추가")
            }.padding(.top, 14)
            Text("알람").font(.system(size: 39, weight: .bold)).padding(.leading, 8).padding(.top, 10)
            ClockImage().padding(.horizontal, -15).padding(.top, 29).padding(.bottom, 51)
            VStack(spacing: 0) {
                if alarms.isEmpty {
                    Button("알람 추가") { selected = Alarm() }
                        .disabled(!ready).frame(maxWidth: .infinity, minHeight: 75)
                }
                ForEach(alarms) { alarm in
                    if alarm.id != alarms.first?.id { Divider() }
                    HStack {
                        Button { selected = alarm } label: {
                            VStack(alignment: .leading, spacing: 8) {
                                HStack(alignment: .firstTextBaseline, spacing: 14) {
                                    Text(alarm.wake < 720 ? "오전" : "오후").font(.title3)
                                    Text(Alarm.time(alarm.wake, twelveHour: true)).font(.system(size: 35, weight: .medium))
                                }
                                HStack {
                                    Text(alarm.repeatLabel == "평일" ? "평일 (월–금)" : alarm.repeatLabel)
                                    if let deadline = alarm.deadline {
                                        Text("· 데드라인 " + Alarm.time(deadline)).foregroundStyle(.red)
                                    }
                                }.font(.system(size: 14)).foregroundStyle(Color.muted)
                                HStack {
                                    Image("WakeReason")
                                    Text(alarm.reason.isEmpty ? "기상 이유 설정" : alarm.reason).lineLimit(1)
                                }.foregroundStyle(Color.muted).font(.system(size: 14))
                            }.frame(maxWidth: .infinity, alignment: .leading).contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .contextMenu {
                            Button("기상 화면 미리보기") { demo = alarm }
                            Button("삭제", role: .destructive) { persist(alarms.filter { $0.id != alarm.id }) }
                        }
                        Toggle("알람 활성화", isOn: Binding(get: { alarm.enabled }, set: { enabled in
                            persist(alarms.map { item in
                                var updated = item
                                if item.id == alarm.id { updated.enabled = enabled }
                                return updated
                            })
                        })).labelsHidden().tint(.accent)
                    }.padding(.vertical, 18)
                }
            }.padding(.horizontal, 18).background(Color.panel, in: RoundedRectangle(cornerRadius: 22))
        }.padding(.horizontal, 18)
    }

    private func persist(_ items: [Alarm]) {
        let sorted = items.sorted { $0.wake < $1.wake }
        do {
            try store.save(sorted)
            alarms = sorted
            selected = nil
        } catch {
            self.error = "알람을 저장하지 못했습니다."
        }
    }
}

import SwiftUI

struct SettingsScreen: View {
    @Binding var device: Bool
    @AppStorage("deviceName") private var name = "WakeupSir"
    @State private var info = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("설정").font(.system(size: 36, weight: .bold)).padding(.top, 32)
            Button { device = true } label: {
                HStack {
                    VStack(alignment: .leading, spacing: 8) {
                        Text(name).font(.title3.bold())
                        Text("연결 안 됨 · W-01").font(.caption).foregroundStyle(Color.muted)
                    }
                    Spacer()
                    Image("Chevron353")
                }.padding(18).background(Color.panel, in: RoundedRectangle(cornerRadius: 20))
            }
            Text("기기 및 소프트웨어").font(.subheadline).foregroundStyle(Color.muted)
            links(["펌웨어 업데이트", "알림 설정"])
            Text("WakeupSir 소식").font(.subheadline).foregroundStyle(Color.muted)
            Button { info = "소식" } label: {
                VStack(alignment: .leading, spacing: 7) {
                    Text("ONE ORB JOURNAL").font(.caption2)
                    Text("더 나은 아침을 위해.").font(.title3.bold())
                    Text("새로운 기능과 제품 이야기").font(.caption)
                    Text("소식 살펴보기 →").font(.caption).foregroundStyle(.brown)
                }.frame(maxWidth: .infinity, alignment: .leading).padding(18)
                    .background(LinearGradient(colors: [.brown.opacity(0.18), .orange.opacity(0.04)],
                                               startPoint: .topLeading, endPoint: .bottomTrailing),
                                in: RoundedRectangle(cornerRadius: 20))
            }
            links(["사용 설명서", "고객 지원", "개인정보 및 약관", "앱 정보"])
        }.padding(.horizontal, 18).buttonStyle(.plain)
            .alert(info, isPresented: Binding(get: { !info.isEmpty }, set: { if !$0 { info = "" } })) {
                Button("확인") { info = "" }
            } message: {
                switch info {
                case "앱 정보": Text("WakeupSir · iOS 프로토타입")
                case "사용 설명서": Text("홈에서 +를 눌러 알람을 추가하세요. 저장된 알람을 길게 누르면 기상 화면 미리보기와 삭제를 선택할 수 있어요.")
                case "펌웨어 업데이트": Text("기기 연결이 필요합니다.")
                default: Text("아직 준비 중입니다.")
                }
            }
    }

    private func links(_ titles: [String]) -> some View {
        VStack(spacing: 0) {
            ForEach(titles, id: \.self) { title in
                if title != titles.first { Divider() }
                Button { info = title } label: {
                    SettingRow(title: title, value: "", icon: "Chevron353")
                }
            }
        }.padding(.horizontal, 18).background(Color.panel, in: RoundedRectangle(cornerRadius: 20))
    }
}

struct DeviceScreen: View {
    @Environment(\.dismiss) private var dismiss
    @AppStorage("deviceName") private var name = "WakeupSir"
    @AppStorage("deviceSound") private var sound = "아날로그"
    @AppStorage("mood") private var mood = "자동"
    @AppStorage("speaker") private var speaker = false
    @State private var rename = false
    @State private var newName = ""
    @State private var info = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 26) {
                Header(title: "기기 설정", back: "Back", cancel: { dismiss() })
                ClockImage().padding(.horizontal, -28).padding(.vertical, 45)
                HStack {
                    VStack(alignment: .leading, spacing: 10) {
                        Button {
                            newName = name
                            rename = true
                        } label: {
                            HStack { Text(name).font(.title3.bold()); Image("EditDevice") }
                        }
                        HStack {
                            Image("Connected").saturation(0)
                            Text("연결 안 됨")
                        }.font(.subheadline).foregroundStyle(Color.muted)
                    }
                    Spacer()
                    Text("W-01").font(.subheadline).foregroundStyle(Color.muted)
                }.padding(.horizontal, 18)
                VStack(spacing: 0) {
                    HStack {
                        Image("Icon")
                        Choice(title: "알람 소리", selection: $sound, values: ["아날로그", "벨", "새소리"], icon: "Chevron353")
                    }
                    Divider()
                    HStack {
                        Image("Icon1")
                        Choice(title: "무드등", selection: $mood, values: ["자동", "켜짐", "꺼짐"], icon: "Chevron353")
                    }
                    Divider()
                    HStack {
                        Image("Icon2")
                        Toggle("블루투스 스피커", isOn: $speaker).tint(.accent)
                    }.frame(height: 52)
                    Divider()
                    Button { info = true } label: {
                        HStack { Image("Icon3"); SettingRow(title: "기기 정보", value: "", icon: "Chevron353") }
                    }
                }.padding(.horizontal, 18).background(Color.panel, in: RoundedRectangle(cornerRadius: 22))
                Text("기기 설정은 이 iPhone에 저장됩니다.").font(.caption).foregroundStyle(Color.muted)
            }.padding(.horizontal, 18)
        }.foregroundStyle(Color.ink).background(Ivory()).buttonStyle(.plain)
            .alert("기기 이름", isPresented: $rename) {
                TextField("이름", text: $newName)
                Button("취소", role: .cancel) {}
                Button("저장") {
                    let cleaned = newName.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !cleaned.isEmpty { name = cleaned }
                }
            }
            .alert("기기 정보", isPresented: $info) {
                Button("확인") {}
            } message: { Text("\(name) · W-01\n연결 안 됨") }
    }
}

import XCTest
@testable import WorkbenchCore

final class SidecarClientTests: XCTestCase {
    /// uv exits at once when it can't build the environment. The next request
    /// has to fail with an error; a SIGPIPE would end this test run, or the app.
    func testRequestToADeadSidecarThrows() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("ws-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let client = SidecarClient(launch: SidecarLaunch(
            uv: URL(fileURLWithPath: "/usr/bin/false"), pythonProject: root, workspace: root
        ))
        try client.start()
        for await _ in client.events {}  // ends with the process

        XCTAssertThrowsError(try client.runFile("scratch.py"))
    }
}

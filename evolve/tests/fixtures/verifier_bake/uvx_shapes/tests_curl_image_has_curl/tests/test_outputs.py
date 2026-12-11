import subprocess


def test_service_serves_the_uppercased_file():
    r = subprocess.run(["curl", "-s", "http://localhost:8080/output.txt"], capture_output=True, text=True)
    assert r.stdout == "HELLO\nWORLD\n"

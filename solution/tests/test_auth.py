import pytest

from .support import post, terminal


@pytest.mark.parametrize("suffix", ["", "/adapter"])
def test_private_access(client, worker, spec, suffix):
    owner = post(client, spec)
    other = post(client, spec)
    path = f"/v1/jobs/{owner['job_id']}{suffix}"
    worker.release.set()
    assert terminal(client, owner)["status"] == "done"
    headers = {"Authorization": "Bearer " + owner["token"]}
    unknown = client.get("/v1/jobs/missing" + suffix, headers=headers)
    assert unknown.status_code == 404
    for invalid in ({}, {"Authorization": "Bearer garbage"}, {"Authorization": "Bearer " + other["token"]},
                    {"Authorization": "Basic " + owner["token"]}, {"Authorization": "Bearer"},
                    [("Authorization", headers["Authorization"]), ("Authorization", "Bearer garbage")]):
        resp = client.get(path, headers=invalid)
        assert resp.status_code == 404
        assert resp.content == unknown.content
    assert client.get(path, headers=headers).status_code == 200

const express = require("express");
const fs = require("fs");
const bodyParser = require("body-parser");
const path = require("path");
const tf = require("@tensorflow/tfjs");

const app = express();
const PORT = 3000;

app.use(bodyParser.json()); // Parse JSON request bodies
// app.use(express.static(__dirname + "/node_modules"));

const model = tf.sequential();

model.add(
    tf.layers.dense({
        units: 1,
        inputShape: [1],
    })
);

model.compile({
    loss: "meanSquaredError",
    optimizer: "adam",
});

// Data for training
// const xs = tf.tensor2d([
//     stringToFixedCodeArray("good"),
//     stringToFixedCodeArray("bad"),
//     stringToFixedCodeArray("good"),
//     stringToFixedCodeArray("bad"),
//     stringToFixedCodeArray("good"),
//     stringToFixedCodeArray("bad"),
//     stringToFixedCodeArray("good"),
//     stringToFixedCodeArray("bad"),
//     stringToFixedCodeArray("good"),
//     stringToFixedCodeArray("bad"),
// ]);
// const xs = tf.tensor1d([
//     0, 1, 10, 11, 100, 101, 110, 111, 1000, 1001, 1010, 1011, 1100, 1101, 1110,
//     1111, 10000,
// ]);
// const ys = tf.tensor2d([
//     [1], [1, 2], [1,3], [1,2,4], [1,5] [1,3,6]
// ]);

function stringToFixedCodeArray(str, length = 50) {
    const codes = str.split("").map((c) => c.charCodeAt(0));
    while (codes.length < length) codes.push(0);
    return codes.slice(0, length);
}

function fixedCodeArrayToString(arr) {
    console.log(
        "Fixed Code Array:",
        arr
            .filter((code) => code !== 0)
            .map((code) => Math.round(Math.abs(code)))
    );

    return arr
        .filter((code) => code !== 0)
        .map((code) => String.fromCharCode(Math.round(Math.abs(code))))
        .join("");
}

// Train and save the model
// const trainAndSaveModel = async () => {
// };

(async () => {
    const [x, y] = [[0], [[0]]];

    var xs = tf.tensor1d(x);
    var ys = tf.tensor2d(y);

    for (let i = 1; i <= 150; i++) {
        xs = tf.tensor1d(x);
        ys = tf.tensor2d(y);

        await model.fit(xs, ys, { epochs: 100 });

        const res = model.predict(tf.tensor1d([4, 1, 0, 5, 8, 25])).dataSync();
        // [1,2,4], [1], [0], [1,5], [1,2,4,8], [1,5,25];

        console.log(res);

        x.push(i);
        y.push(
            Array(i)
                .fill()
                .map((a, b) => i - b)
                .reverse()
                .filter((a) => i % a == 0)
        );
    }

    // const res = model
    //     .predict(
    //         tf.tensor2d([
    //             stringToFixedCodeArray("good"),
    //             stringToFixedCodeArray("bad"),
    //         ])
    //     )
    //     .dataSync();
})();

// const clients = [];

app.get("/", (req, res) => {
    res.sendFile(path.join(__dirname, "index.html"));
});

app.get("/events", (req, res) => {
    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache");
    res.setHeader("Connection", "keep-alive");
    res.setHeader("Access-Control-Allow-Origin", "*"); // Allow CORS for all origins
    res.setHeader("Access-Control-Allow-Methods", "GET, POST"); // Allow GET and POST methods

    clients.push(res); // Add the response to the clients array

    req.on("close", () => {
        // Remove the response from the clients array when the connection is closed
        const index = clients.indexOf(res);
        if (index !== -1) {
            clients.splice(index, 1);
        }
    });
});

app.post("/train", async (req, res) => {
    trainAndSaveModel(
        tf.tensor3d([[req.body.xs]], [1, 1, 2]),
        tf.tensor3d([[req.body.ys]], [1, 1, 2])
    ).then((d) => res.send("done"));
});

app.post("/predict", async (req, res) => {
    let model2 = model;

    const predictions = [
        ...model2.predict(tf.tensor2d(req.body.input, [2, 1])).dataSync(),
    ];

    model2.predict(tf.tensor2d(req.body.input, [2, 1])).print();

    res.send(predictions);
});

app.post("/save-model", (req, res) => {
    try {
        const modelData = req.body; // Get the model JSON from the request body

        // Define the path to save the model file
        const modelFilePath = path.join(__dirname, "mymodel.json");

        // Write the model data to a file (model.json)
        fs.writeFileSync(
            modelFilePath,
            JSON.stringify(modelData, null, 2),
            "utf8"
        );

        // Respond back to the client
        res.send("Model saved successfully");
    } catch (error) {
        res.status(500).send("Error saving model: " + error.message);
    }
});

app.listen(PORT, () => {
    console.log(`Server is running on http://localhost:${PORT}`);
});

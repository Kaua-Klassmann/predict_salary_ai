use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{BufRead, BufReader},
};

use tch::{
    Device, Kind, Reduction, Tensor,
    nn::{self, OptimizerConfig},
};

struct Dataset {
    features: Vec<f32>,
    workclass: Vec<i32>,
    educations: Vec<i32>,
    maritals: Vec<i32>,
    occupations: Vec<i32>,
    relations: Vec<i32>,
    races: Vec<i32>,
    countries: Vec<i32>,
    targets: Vec<f32>,
}

fn read_dataset(dataset: &str) -> Dataset {
    let reader = BufReader::new(File::open(dataset).unwrap());

    let mut features = Vec::new();
    let mut workclass = Vec::new();
    let mut educations = Vec::new();
    let mut maritals = Vec::new();
    let mut occupations = Vec::new();
    let mut relations = Vec::new();
    let mut races = Vec::new();
    let mut countries = Vec::new();
    let mut targets = Vec::new();

    let mut workclass_map = HashMap::new();
    let mut educations_map = HashMap::new();
    let mut maritals_map = HashMap::new();
    let mut occupations_map = HashMap::new();
    let mut relations_map = HashMap::new();
    let mut races_map = HashMap::new();
    let mut countries_map = HashMap::new();

    for line in reader.lines() {
        let Ok(line) = line else {
            break;
        };

        let line = line.split(", ").collect::<Vec<&str>>();

        features.extend(vec![
            line[0].parse::<f32>().unwrap(),
            line[2].parse::<f32>().unwrap(),
            line[4].parse::<f32>().unwrap(),
            if line[9] == "Male" { 1. } else { 0. },
            line[10].parse::<f32>().unwrap(),
            line[11].parse::<f32>().unwrap(),
            line[12].parse::<f32>().unwrap(),
        ]);

        let workclass_id = if let Some(&workclass_id) = workclass_map.get(line[1]) {
            workclass_id
        } else {
            workclass_map.insert(line[1].to_string(), workclass_map.len() as i32);
            workclass_map.len() as i32 - 1
        };
        workclass.push(workclass_id);

        let educations_id = if let Some(&educations_id) = educations_map.get(line[3]) {
            educations_id
        } else {
            educations_map.insert(line[3].to_string(), educations_map.len() as i32);
            educations_map.len() as i32 - 1
        };
        educations.push(educations_id);

        let maritals_id = if let Some(&marials_id) = maritals_map.get(line[5]) {
            marials_id
        } else {
            maritals_map.insert(line[5].to_string(), maritals_map.len() as i32);
            maritals_map.len() as i32 - 1
        };
        maritals.push(maritals_id);

        let occupations_id = if let Some(&occupations_id) = occupations_map.get(line[6]) {
            occupations_id
        } else {
            occupations_map.insert(line[6].to_string(), occupations_map.len() as i32);
            occupations_map.len() as i32 - 1
        };
        occupations.push(occupations_id);

        let relations_id = if let Some(&relations_id) = relations_map.get(line[7]) {
            relations_id
        } else {
            relations_map.insert(line[7].to_string(), relations_map.len() as i32);
            relations_map.len() as i32 - 1
        };
        relations.push(relations_id);

        let races_id = if let Some(&race_id) = races_map.get(line[8]) {
            race_id
        } else {
            races_map.insert(line[8].to_string(), races_map.len() as i32);
            races_map.len() as i32 - 1
        };
        races.push(races_id);

        let country_id = if let Some(&country_id) = countries_map.get(line[13]) {
            country_id
        } else {
            countries_map.insert(line[13].to_string(), countries_map.len() as i32);
            countries_map.len() as i32 - 1
        };
        countries.push(country_id);

        targets.push(if line[14] == "<=50K" { 1. } else { 0. });
    }

    Dataset {
        features,
        workclass,
        educations,
        maritals,
        occupations,
        relations,
        races,
        countries,
        targets,
    }
}

fn main() {
    tch::manual_seed(42);

    let device = Device::cuda_if_available();
    let vs = nn::VarStore::new(device);
    let root = &vs.root();

    // read dataset
    let train = read_dataset("adult.data");
    let test = read_dataset("adult.test");

    let workclass_count = HashSet::<i32>::from_iter(train.workclass.clone()).len() as i64;
    let educations_count = HashSet::<i32>::from_iter(train.educations.clone()).len() as i64;
    let maritals_count = HashSet::<i32>::from_iter(train.maritals.clone()).len() as i64;
    let occupations_count = HashSet::<i32>::from_iter(train.occupations.clone()).len() as i64;
    let relations_count = HashSet::<i32>::from_iter(train.relations.clone()).len() as i64;
    let races_count = HashSet::<i32>::from_iter(train.races.clone()).len() as i64;
    let country_count = HashSet::<i32>::from_iter(train.countries.clone()).len() as i64;

    // create tensors
    let mut x_train = Tensor::from_slice(&train.features)
        .reshape([train.features.len() as i64 / 7, 7])
        .to_kind(Kind::Float)
        .to_device(device);

    let mean = x_train.mean_dim(0, false, Kind::Float);
    let std = x_train.std_dim(0, false, false);

    x_train = (x_train - mean) / std;

    let workclass_train = Tensor::from_slice(&train.workclass)
        .reshape([train.workclass.len() as i64, 1])
        .to_kind(Kind::Int64)
        .to_device(device);
    let educations_train = Tensor::from_slice(&train.educations)
        .reshape([train.educations.len() as i64, 1])
        .to_kind(Kind::Int64)
        .to_device(device);
    let maritals_train = Tensor::from_slice(&train.maritals)
        .reshape([train.maritals.len() as i64, 1])
        .to_kind(Kind::Int64)
        .to_device(device);
    let occupations_train = Tensor::from_slice(&train.occupations)
        .reshape([train.occupations.len() as i64, 1])
        .to_kind(Kind::Int64)
        .to_device(device);
    let relations_train = Tensor::from_slice(&train.relations)
        .reshape([train.relations.len() as i64, 1])
        .to_kind(Kind::Int64)
        .to_device(device);
    let races_train = Tensor::from_slice(&train.races)
        .reshape([train.races.len() as i64, 1])
        .to_kind(Kind::Int64)
        .to_device(device);
    let country_train = Tensor::from_slice(&train.countries)
        .reshape([train.countries.len() as i64, 1])
        .to_kind(Kind::Int64)
        .to_device(device);
    let y_train = Tensor::from_slice(&train.targets)
        .reshape([train.targets.len() as i64, 1])
        .to_kind(Kind::Float)
        .to_device(device);

    let mut x_test = Tensor::from_slice(&test.features)
        .reshape([test.features.len() as i64 / 7, 7])
        .to_kind(Kind::Float)
        .to_device(device);

    let mean = x_test.mean_dim(0, false, Kind::Float);
    let std = x_test.std_dim(0, false, false);

    x_test = (x_test - mean) / std;

    let workclass_test = Tensor::from_slice(&test.workclass)
        .reshape([test.workclass.len() as i64, 1])
        .to_kind(Kind::Int64)
        .to_device(device);
    let educations_test = Tensor::from_slice(&test.educations)
        .reshape([test.educations.len() as i64, 1])
        .to_kind(Kind::Int64)
        .to_device(device);
    let maritals_test = Tensor::from_slice(&test.maritals)
        .reshape([test.maritals.len() as i64, 1])
        .to_kind(Kind::Int64)
        .to_device(device);
    let occupations_test = Tensor::from_slice(&test.occupations)
        .reshape([test.occupations.len() as i64, 1])
        .to_kind(Kind::Int64)
        .to_device(device);
    let relations_test = Tensor::from_slice(&test.relations)
        .reshape([test.relations.len() as i64, 1])
        .to_kind(Kind::Int64)
        .to_device(device);
    let races_test = Tensor::from_slice(&test.races)
        .reshape([test.races.len() as i64, 1])
        .to_kind(Kind::Int64)
        .to_device(device);
    let country_test = Tensor::from_slice(&test.countries)
        .reshape([test.countries.len() as i64, 1])
        .to_kind(Kind::Int64)
        .to_device(device);
    let y_test = Tensor::from_slice(&test.targets)
        .reshape([test.targets.len() as i64, 1])
        .to_kind(Kind::Float)
        .to_device(device);

    // create model
    let workclass_embedding_dim = 3;
    let educations_embedding_dim = 4;
    let maritals_embedding_dim = 3;
    let occupations_embedding_dim = 4;
    let relations_embedding_dim = 3;
    let races_embedding_dim = 3;
    let country_embedding_dim = 6;

    let workclass_embedding = nn::embedding(
        root,
        workclass_count,
        workclass_embedding_dim,
        Default::default(),
    );
    let educations_embedding = nn::embedding(
        root,
        educations_count,
        educations_embedding_dim,
        Default::default(),
    );
    let maritals_embedding = nn::embedding(
        root,
        maritals_count,
        maritals_embedding_dim,
        Default::default(),
    );
    let occupations_embedding = nn::embedding(
        root,
        occupations_count,
        occupations_embedding_dim,
        Default::default(),
    );
    let relations_embedding = nn::embedding(
        root,
        relations_count,
        relations_embedding_dim,
        Default::default(),
    );
    let races_embedding = nn::embedding(root, races_count, races_embedding_dim, Default::default());
    let country_embedding = nn::embedding(
        root,
        country_count,
        country_embedding_dim,
        Default::default(),
    );

    let model = nn::seq_t()
        // linear1
        .add(nn::linear(
            root,
            x_train.size()[1]
                + workclass_embedding_dim
                + educations_embedding_dim
                + maritals_embedding_dim
                + occupations_embedding_dim
                + relations_embedding_dim
                + races_embedding_dim
                + country_embedding_dim,
            64,
            Default::default(),
        ))
        .add(nn::batch_norm1d(root, 64, Default::default()))
        .add_fn(|xs| xs.leaky_relu())
        // linear2
        .add(nn::linear(root, 64, 128, Default::default()))
        .add(nn::batch_norm1d(root, 128, Default::default()))
        .add_fn(|xs| xs.leaky_relu())
        .add_fn_t(|xs, train| xs.dropout(0.25, train))
        // out
        .add(nn::linear(root, 128, 1, Default::default()))
        .add_fn(|xs| xs.sigmoid());

    let mut opt = nn::Adam {
        wd: 1e-4,
        ..Default::default()
    }
    .build(&vs, 1e-4)
    .unwrap();

    // train model
    for epoch in 0..=2_000 {
        let x_train = Tensor::cat(
            &[
                &x_train,
                &workclass_train.apply(&workclass_embedding).squeeze(),
                &educations_train.apply(&educations_embedding).squeeze(),
                &maritals_train.apply(&maritals_embedding).squeeze(),
                &occupations_train.apply(&occupations_embedding).squeeze(),
                &relations_train.apply(&relations_embedding).squeeze(),
                &races_train.apply(&races_embedding).squeeze(),
                &country_train.apply(&country_embedding).squeeze(),
            ],
            1,
        );
        let y_pred = x_train.apply_t(&model, true);

        let loss = y_pred.binary_cross_entropy::<Tensor>(&y_train, None, Reduction::Mean);

        opt.backward_step(&loss);

        if epoch % 10 == 0 {
            let x_test = Tensor::cat(
                &[
                    &x_test,
                    &workclass_test.apply(&workclass_embedding).squeeze(),
                    &educations_test.apply(&educations_embedding).squeeze(),
                    &maritals_test.apply(&maritals_embedding).squeeze(),
                    &occupations_test.apply(&occupations_embedding).squeeze(),
                    &relations_test.apply(&relations_embedding).squeeze(),
                    &races_test.apply(&races_embedding).squeeze(),
                    &country_test.apply(&country_embedding).squeeze(),
                ],
                1,
            );
            let y_pred = x_test.apply_t(&model, false);

            let loss = y_pred.binary_cross_entropy::<Tensor>(&y_test, None, Reduction::Mean);

            println!("Epoch {} - Loss {:?}", epoch, loss);

            let acc = y_pred
                .round()
                .eq_tensor(&y_test)
                .sum(Kind::Int64)
                .double_value(&[])
                * 100.
                / y_test.size()[0] as f64;

            println!("Acc {}%", acc);
        }
    }
}
